import test from "node:test";
import assert from "node:assert/strict";
import {marksInside, observationAt, observationIndex, visibleGroups} from "../web/editor-observations.js";
import {contourFaceLabels, reviewFrame} from "../web/editor-marks.js";
import {frameDetailValues} from "../web/video-frame-details.js";
import {overlayCrop} from "../web/editor-snapshot.js";
import {timelineScaleLabel, timelineTickStep} from "../web/video-timeline.js";

const outer = [.2,.2,.55,.55], inner = [.35,.45,.25,.09];
const report = {
  objectTimeline: [{label: "laptop", id: "l1", boxSamples: [[900, outer], [1200, outer], [2300, outer]]}],
  sceneEvidence: {frames: [900, 1900, 3000].map(timeMs =>
    ({timeMs, shot: 0, text: [{text: "10:30", box: inner}]}))},
};

test("nested OCR chooses letters first, preserves parent identity and never fills measurement gaps", () => {
  const original = JSON.stringify(report);
  const index = observationIndex(report);
  const pin = index.tracks.get("object/l1").samples[0];
  const view = {index, mode: "technical", hidden: new Set(), objects: true};
  const frame = reviewFrame(view, 900, undefined, pin);
  assert.deepEqual(marksInside(frame.points, .4, .5).map(p => p.label), ["10:30", "laptop"]);
  assert.equal(observationAt(index.tracks.get(pin.trackKey), 1900), undefined);
  assert.deepEqual(reviewFrame(view, 1900, null, pin).points.map(p => p.kind), ["text"]);
  assert.equal(reviewFrame({...view, mode:"selection"}, 1900, null, pin).points.length, 0);
  assert.equal(reviewFrame({...view, mode:"selection"}, 1200, null, pin).points[0].trackId, "l1");
  view.hidden.add(pin.trackKey);
  assert.equal(reviewFrame(view, 900, null, pin).points.length, 1);
  assert.equal(JSON.stringify(report), original);
});

test("visually dense groups retain every timestamp and split into independent points on zoom", () => {
  const points = Array.from({length: 20}, (_, i) => ({timeMs: 200 + i*400}));
  const zoomed = visibleGroups(points, 0, 900, 30, .1);
  assert.equal(zoomed.length, 20);
  const packed = visibleGroups(points, 0, 900, 30, .003);
  assert.equal(packed.length, 1);
  assert.deepEqual(packed[0].points, points);
  assert.deepEqual(visibleGroups(points, 7000, 800, 0, .1), []);
});

test("contours use the displayed frame and map only unique spatial matches", () => {
  const faces = [[18,.75,.41,.053,.12,0,17], [19,.42,.31,.046,.113,0,18], [20,.13,.36,.062,.15,0,19]];
  const frame = {timeMs:18685, endMs:18727, faces:[
    {trackId:"f22", box:[.132,.387,.068,.138]},
    {trackId:"f25", box:[.751,.420,.056,.107]},
    {trackId:"f24", box:[.425,.322,.051,.102]}]};
  const labels = contourFaceLabels(faces, frame.faces);
  assert.deepEqual(["f22","f24","f25"].map(id => labels.get(id)), ["Лицо 19","Лицо 18","Лицо 17"]);
  assert.equal(contourFaceLabels([...faces,[21,...faces[0].slice(1,6),30]], frame.faces).has("f25"), false);
  assert.equal(contourFaceLabels(faces, [...frame.faces,{...frame.faces[0],trackId:"f23"}]).has("f22"), false);
  const index = observationIndex({faceMotion:{frames:[frame]}});
  const layer = reviewFrame({index, mode:"technical", hidden:new Set()}, 18730, frame);
  assert.equal(layer.points.length, 3);
  assert.equal(layer.points[0].timeMs, frame.timeMs);
});

test("missing iris never becomes a gaze angle or a speaker assignment", () => {
  const face = {trackId:"f1", box:outer, metrics:{yawDeg:32.3}, gaze:null};
  const frame = {timeMs:0, endMs:125, faces:[face]};
  const index = observationIndex({faceMotion:{frames:[frame]}});
  const track = index.tracks.get("face/f1");
  const point = observationAt(track, 120);
  assert.equal(point.contourId, "f1");
  assert.equal(point.speaker, undefined);
  assert.match(point.text, /32.3/);
  assert.doesNotMatch(point.text, /→|←/);
  assert.equal(observationAt(track,125), undefined);
  const layer = reviewFrame({index, mode:"technical", hidden:new Set(["face/f1"])}, 0, frame);
  assert.deepEqual(layer.contours.faces, []);
  assert.equal(frame.faces.length, 1);
});

test("isolation without a shot never displays a placeholder or a guessed shot", () => {
  const frame = {faces: [], marks: new Map()};
  assert.equal(frameDetailValues(frame).shot, "");
  assert.equal(frameDetailValues({...frame, shot:null}).shot, "");
  assert.equal(frameDetailValues({...frame, shot:4}).shot, "4");
});

test("a one hour overview has readable labels and a bounded ruler", () => {
  const scale = .76 * 1000 / 3600000;
  assert.equal(timelineScaleLabel(scale), "4.74 s/px");
  assert.equal(timelineTickStep(3600000,scale,78), 600000);
  const duration = 24*3600000;
  assert.ok(timelineTickStep(duration,.4,68) >= duration / 300);
});

test("PNG overlay crop removes the player margins for wide and portrait footage", () => {
  assert.deepEqual(overlayCrop(1600,900,900,1600),[546.875,0,506.25,900]);
  assert.deepEqual(overlayCrop(900,1600,1600,900),[0,546.875,900,506.25]);
});

test("connect only neighbouring detector checks of one track, never OCR, a missed check, a cut or a long pause", () => {
  const stamps = [0, 150, 250, 400, 550, 700, 850, 1000, 1200, 1300, 2500];
  const frames = stamps.map(timeMs => ({timeMs, shot: timeMs < 1200 ? 1 : 2,
    objectChecked: timeMs !== 150, text: [{text:"same", box:inner}]}));
  const track = (id, times) => ({id, label:"cup", boxSamples:times.map(time => [time, outer])});
  const data = {
    sceneEvidence: {frames, shotStartsMs:[850]},
    objectTimeline: [track("a", [250, 0, 400, 700, 850, 1000, 1200, 1300, 2500]), track("b", [550])],
  };
  const index = observationIndex(data);
  const cup = index.tracks.get("object/a");
  assert.deepEqual(cup.runs, [{startMs:0, endMs:400}, {startMs:850, endMs:1000}, {startMs:1200, endMs:1300}]);
  assert.deepEqual(index.tracks.get("object/b").runs, []);
  assert.equal(observationAt(cup, 150), undefined);
  assert.equal(observationAt(cup, 550), undefined);
  const view = {index, mode:"technical", hidden:new Set(), objects:true};
  const preview = reviewFrame(view, 125);
  assert.equal(preview.points.length, 0);
  assert.equal(preview.guides[0].label, "≈ cup");
  assert.equal(preview.guides[0].sampleId, undefined);
  for (const at of [0, 250, 510, 780, 1120, 1460, 2510]) {
    assert.deepEqual(reviewFrame(view, at).guides, []);
  }
  for (const change of [{mode:"selection"}, {objects:false}, {uiOnly:true}, {hidden:new Set(["object/a"])}]) {
    assert.deepEqual(reviewFrame({...view,...change}, 125).guides, []);
  }
  assert.equal([...index.tracks.values()].some(row => row.kind === "text" && row.runs?.length), false);
  assert.deepEqual(observationIndex(report).tracks.get("object/l1").runs, []);
});

test("face contour links stop at gaps and do not connect different IDs", () => {
  const frames = [0,100,200,400,500].map(timeMs => ({timeMs, endMs:timeMs+100,
    faces:[{trackId:timeMs === 500 ? "f2" : "f1", box:outer}]}));
  const {tracks} = observationIndex(null, {frames});
  assert.deepEqual(tracks.get("face/f1").runs, [{startMs:0, endMs:200}]);
  assert.deepEqual(tracks.get("face/f2").runs, []);
  const base = observationIndex({sceneEvidence:{shotStartsMs:[100]}});
  const fromPage = observationIndex(null, {frames}, base.cuts);
  assert.deepEqual(fromPage.tracks.get("face/f1").runs, [{startMs:100,endMs:200}]);
  const fromReport = observationIndex({videoEvidence:{editorTimeline:{shots:[{startMs:99}]}},faceMotion:{frames}});
  assert.deepEqual(fromReport.tracks.get("face/f1").runs, [{startMs:100,endMs:200}]);
});

test("UI wireframe is exact, opt-in, distinct from OCR and scoped to measured windows", () => {
  const data = {frameGeometry: {
    samples: [99, 100, 200].map(timeMs => ({timeMs, interfaceBlocks: [{box: outer}, null, {box:[1,2,3,4]}],
      uiHypotheses:[{box:inner}]})),
    windows:[{startMs:100,endMs:200,status:"ok"}]
  }, sceneEvidence:{frames:[{timeMs:300,interfaces:[{panelType:"graphic-ui", elements:[{box:inner}]}]}]}};
  const source = JSON.stringify(data);
  const index = observationIndex(data);
  const view = {index, hidden:new Set(), mode:"technical", uiOnly:true};
  assert.deepEqual(index.structure.samples.map(p=>p.timeMs), [100,300]);
  assert.equal(index.byTime.size,0);
  assert.equal(observationIndex(report).structure, undefined);
  const frame = reviewFrame(view,100);
  assert.deepEqual(frame.layout.shapes, [{box:outer,candidate:false},{box:inner,candidate:true}]);
  assert.deepEqual(frame.points, []);
  assert.equal(reviewFrame(view,101).layout,undefined);
  assert.equal(reviewFrame({...view,uiOnly:false},100).layout,undefined);
  assert.equal(reviewFrame({...view,mode:"selection"},100,undefined,{trackKey:"object/x"}).layout,undefined);
  assert.equal(reviewFrame({...view,uiOnly:false},100,undefined,frame.layout).layout,frame.layout);
  view.hidden.add(index.structure.key);
  assert.equal(reviewFrame(view,100).layout,undefined);
  assert.equal(JSON.stringify(data),source);
});
