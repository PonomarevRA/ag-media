"""One private synthesis process per POSIX Studio host, explicitly enabled or qualified."""

import atexit
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
from threading import Lock, Timer, current_thread
from time import monotonic

from voice_paths import temporary_directory
from voice_studio import inference_pilot, inference_queue
from voice_studio.core import synthesis_memory
from voice_studio.core.analysis_cancel import POLL_SECONDS, acquire_for_analysis, check_cancelled, kill_worker
from voice_studio.core.worker_process import worker_command
from voice_studio.synthesis.worker_watchdog import STALLED_EXIT


MAX_REQUEST = 1024 * 1024
PRESSURE_SECONDS = 5.0


def _identity(model, python, env, weights, job, *, calibration=False):
    """Fingerprint local assets and settings without retaining job data."""
    refs = job.get("references") or []
    if not refs or not (refs[0].get("text") or "").strip() or job.get("seed") is None:
        return None
    identity = [model, env]
    if model == "f5":
        if not job.get("vocab") or not job.get("vocoder"):
            return None
        vocoder = Path(job["vocoder"])
        assets = [python, weights, job["vocab"], vocoder / "config.yaml", vocoder / "pytorch_model.bin"]
        identity.extend([job["architecture"], job["device"]])
    else:
        from voice_studio.synthesis.omnivoice import ARTIFACTS

        assets = [python, *(Path(weights).parent / name for name in ARTIFACTS)]
        # OmniVoice initializes random parameters before loading trained weights.
        # Its saved post-load RNG state is valid for this seed only.
        if not calibration:
            identity.append(job["seed"])
    for item in assets:
        path = Path(item)
        if not path.is_file():
            return None
        info = path.stat()
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        identity.append((str(path.absolute()), stamp))
    return sha256(json.dumps(identity, sort_keys=True).encode()).digest()


def _idle_seconds():
    """Use the pilot idle limit unless a valid TTS override is configured."""
    try:
        value = float(os.getenv("AG_MEDIA_RESIDENT_IDLE_SECONDS", ""))
        if 0.05 <= value <= 3600:
            return value
    except ValueError:
        pass
    return inference_pilot.idle_seconds()


def _remaining(deadline):
    """Keep queuing, startup and inference within one monotonic deadline."""
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def _exchange(child, channel, request, deadline):
    """Use a private socket so runtime logs can never be mistaken for a reply."""
    pending = memoryview(request)
    while pending:
        check_cancelled()
        channel.settimeout(min(POLL_SECONDS, _remaining(deadline)))
        try:
            sent = channel.send(pending)
        except TimeoutError:
            continue
        if not sent:
            raise BrokenPipeError
        pending = pending[sent:]
    while True:
        check_cancelled()
        channel.settimeout(min(POLL_SECONDS, _remaining(deadline)))
        try:
            reply = channel.recv(1)
        except TimeoutError:
            continue
        if reply == b"E":
            raise ValueError("Модель не завершила синтез. Повторите дубль.")
        if not reply:
            # A watchdog exit is a failed take. Do not replay the same stalled operation.
            if child.wait(timeout=min(POLL_SECONDS, _remaining(deadline))) == STALLED_EXIT:
                raise ValueError("Модель зависла в ожидании внутренней операции. Повторите дубль.")
        if reply not in (b"0", b"1"):
            raise OSError("Synthesis worker did not confirm the take")
        return reply == b"1"


class _Worker:
    """Serialize calls and hold the Studio reservation until the child is reaped."""

    def __init__(self):
        """Do not start a thread or acquire a slot until an eligible request arrives."""
        self.lock = Lock()
        self.adaptive = False
        self.automatic = False
        self.measured = None
        self.slot = None
        self.expires = 0
        self.resources = ExitStack()
        self.child = self.channel = self.identity = self.timer = None

    def _reset(self):
        """Stop the process group before removing scratch data and releasing its slot."""
        if self.timer:
            self.timer.cancel()
        self.timer = self.child = self.channel = self.identity = None
        self.slot = self.measured = None
        self.resources.close()

    def close(self):
        """Wait for any in-flight render, then release all child resources."""
        with self.lock:
            self._reset()

    def evict_idle(self, expected=None):
        """Let the memory pool reclaim idle weights without waiting for a busy renderer."""
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.child is None or (expected is not None and self.child is not expected):
                return False
            self._reset()
            return True
        finally:
            self.lock.release()

    def _schedule(self, remaining):
        """Check host pressure periodically while the model is idle, never during synthesis."""
        delay = min(remaining, PRESSURE_SECONDS) if self.adaptive or self.automatic else remaining
        self.timer = Timer(delay, self._expire)
        self.timer.daemon = True
        self.timer.start()

    def _expire(self):
        """Ignore timers from earlier takes, without extending the original idle deadline."""
        with self.lock:
            if self.timer is not current_thread():
                return
            remaining = self.expires - monotonic()
            release = remaining <= 0 or (self.adaptive and synthesis_memory.idle_pressure())
            if self.automatic and not release:
                if self.measured:
                    release = not self._within_charge()
                else:
                    from voice_studio.hardware_schedule import current
                    schedule = current("idle")
                    release = not schedule or not schedule.tts
            if release:
                self._reset()
            else:
                self._schedule(remaining)

    def _within_charge(self):
        """Reconsider idle retention when the measured cost or shared envelope changes."""
        from voice_studio.hardware_schedule import detached_reserve
        from voice_studio.model_manager import MANAGER

        limit = MANAGER.plan().resident_mib - detached_reserve()
        return self.slot.charge <= self.measured.charge <= limit

    def _start(self, model, python, weights, env, deadline, charge, measured):
        """Pass only the child end of the socket and give temp files a private root."""
        stack = self.resources
        if charge:
            from voice_studio.model_manager import MANAGER
            # The reservation survives the request, including warm idle time.
            lease = MANAGER.lease("automatic-tts", charge, self.close, until_exit=True)
            if not stack.enter_context(lease):
                self._reset()
                return False
        slot = synthesis_memory.worker_slot(model, weights, env, _remaining(deadline), measured=measured)
        worker_env, _ = stack.enter_context(slot)
        self.automatic = bool(charge)
        self.slot = getattr(worker_env, "slot", None)
        self.measured = measured
        if charge and (not self.slot or self.slot.charge > charge):
            self._reset()
            return False
        if charge and measured and self.slot.amount != measured.amount:
            self._reset()
            return False
        self.adaptive = synthesis_memory.adaptive_worker(worker_env)
        scratch = stack.enter_context(temporary_directory(prefix="resident-tts-"))
        parent, child = socket.socketpair()
        self.channel = stack.enter_context(parent)
        with child:
            command = worker_command(python, "voice_studio.workers.resident_tts", child.fileno(), model)
            self.child = subprocess.Popen(
                command, env=dict(worker_env, TMPDIR=scratch), pass_fds=(child.fileno(),),
                start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
        stack.callback(kill_worker, self.child, isolated=True)
        # A delayed callback from the pool cannot evict a newer worker.
        evict = partial(self.evict_idle, self.child)
        stack.enter_context(synthesis_memory.watch_worker(worker_env, self.child.pid, evict))
        return True

    def _connect(self, model, python, weights, env, deadline, charge, measured):
        """A one-shot fallback is safe only until the workload reaches the channel."""
        self._reset()
        try:
            return self._start(model, python, weights, env, deadline, charge, measured)
        except (OSError, subprocess.SubprocessError) as exc:
            self._reset()
            inference_pilot.event("tts_resident_fallback", reason=type(exc).__name__)
            return False

    def request(self, model, python, weights, env, job, deadline, charge=0, *, measured=None):
        """Run a single take. Drop the interpreter on any incomplete exchange."""
        if not acquire_for_analysis(self.lock, _remaining(deadline)):
            raise TimeoutError
        try:
            if self.timer:
                self.timer.cancel()
            identity = _identity(model, python, env, weights, job)
            request = json.dumps(job).encode() + b"\n"
            if identity is None or len(request) > MAX_REQUEST:
                self._reset()
                return False
            cold = self.identity != identity or self.child.poll() is not None
            if self.automatic != bool(charge) or self.measured != measured:
                cold = True
            if cold:
                if not self._connect(model, python, weights, env, deadline, charge, measured):
                    return False
                self.identity = identity
            elif not synthesis_memory.can_reuse(model, self.slot, charge):
                self._reset()
                return False
            reusable = _exchange(self.child, self.channel, request, deadline)
            check_cancelled()
            inference_pilot.event("tts_resident", model=model, cold=cold, pid=self.child.pid, reusable=reusable)
            if not reusable or (self.automatic and measured and not self._within_charge()):
                self._reset()
                return True
            idle = _idle_seconds()
            self.expires = monotonic() + idle
            self._schedule(idle)
            return True
        except BaseException:
            self._reset()
            raise
        finally:
            self.lock.release()


_WORKER = _Worker()


def close():
    """Release the host's active resident after any current take."""
    _WORKER.close()


atexit.register(close)


def try_generate(model, python, weights, env, job_json, deadline, *, measured=None):
    """Try eligible local workers once. Never replay an unacknowledged take."""
    if (os.name != "posix" or model not in ("f5", "omnivoice") or not weights
            or Path(weights).suffix != ".safetensors"):
        _WORKER.evict_idle()
        return False
    charge = 0
    job = json.loads(job_json)
    if "AG_MEDIA_RESIDENT_TTS" not in env:
        if measured:
            charge = measured.charge
        elif model == "omnivoice":
            from voice_studio.hardware_schedule import current
            schedule = current("tts")
            if schedule and schedule.tts:
                charge = schedule.charge
        if charge:
            env = dict(env, AG_MEDIA_RESIDENT_TTS="1")
    if env.get("AG_MEDIA_RESIDENT_TTS") != "1":
        _WORKER.evict_idle()
        return False
    try:
        if inference_queue.enabled():
            if len(job_json.encode()) > MAX_REQUEST or _identity(model, python, env, weights, job) is None:
                _WORKER.evict_idle()
                return False
        with inference_queue.synthesis_slot(deadline, check_cancelled):
            return _WORKER.request(model, python, weights, env, job, deadline, charge, measured=measured)
    except TimeoutError as exc:
        raise ValueError("Модель превысила время синтеза. Повторите дубль.") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Процесс синтеза не подтвердил завершение дубля.") from exc
