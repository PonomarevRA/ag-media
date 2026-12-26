"""File sizes and SHA-256 pins for the exact MLX revisions in commercial_voice."""

from voice_studio.synthesis.omnivoice import ARTIFACTS

FILES = {
    "omnivoice": {
        **ARTIFACTS,
        "README.md": (3433, "567ce176d98449efacb37734bd4e97dfb4db539cb60427a48f0797e9fd2de537"),
        "audio_tokenizer/LICENSE": (9171, "ac933dc084d119bd20401956b90d11ae87c248b2da62622cd580d82cdf2fa049"),
        "audio_tokenizer/README.md": (5174, "0336368f8274a5ed09f54cee8d56a851ecee96026d9f391a6735762c16608a60"),
        "chat_template.jinja": (4168, "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"),
    },
    "qwen": {
        "README.md": (1026, "a07a52fb57724ce19ec9e89be3a8f58b1edd8211c1330e6fd97b253686c25223"),
        "config.json": (5522, "ba59b8d2d47746e844f6a96e2232a969d8d89dcc34450fbad94d912bb9ee2e27"),
        "generation_config.json": (245, "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa"),
        "merges.txt": (1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
        "model.safetensors": (1024490700, "07dcb37b323614af64624af687876edd5c9a8b442da2a7b549d62f9ba2770ec1"),
        "model.safetensors.index.json": (77731, "86f65f69204f3fb9dc5ec22ed94da4865594c901b45d2508c60a5931d12787d4"),
        "preprocessor_config.json": (127, "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119"),
        "speech_tokenizer/config.json": (2336, "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"),
        "speech_tokenizer/configuration.json": (76, "6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd"),
        "speech_tokenizer/model.safetensors": (682293092, "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
        "speech_tokenizer/preprocessor_config.json": (234, "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb"),
        "tokenizer_config.json": (7344, "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670"),
        "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    },
    "chatterbox": {
        "Cangjie5_TC.json": (1920163, "7073fd9de919443ae88e0bd2449917a65fe54898a4413ed1edcc4b67f28bce8c"),
        "README.md": (1289, "46c84fad9fced28abe32cd11a0ed6eb05ca25df722893bf4c3ddc7a03bd94343"),
        "config.json": (666, "b2097a15078624f41fcdaad9fc82f7b91ab0d39771aebc1af1775b0feaafe309"),
        "model.safetensors": (2711113780, "e702f2c441e040bd360e59a86c85d462539759d665e41cfd1938adadd74187a3"),
        "tokenizer.json": (69989, "69632f47220a788a52ce2661d096453c5655e9bf25289d89a8d832c46ee07dbf"),
    },
    "s3tokenizer": {
        "README.md": (459, "7114249e13d3487e1b3d7f5f91fefdce746679342dca7afc8e52b1617b66bea5"),
        "config.json": (126, "8591fcc0eaae8c2bbfc69cf9d439933ecdf2d58cb9be63d00ce88736c4f2aa9d"),
        "model.safetensors": (494868984, "928726bc1f206a613d36b8f49e297eae9c5593a21bf9b92ddfe2c23f85eb92cc"),
    },
}
