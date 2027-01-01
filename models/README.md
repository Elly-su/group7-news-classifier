# models/

The fine-tuned model goes here, in a folder named `distilbert-agnews`.

It is **not** committed to Git: the weights are around 260 MB and GitHub
rejects files over 100 MB. Everything in this folder except this file and
`.gitkeep` is ignored.

## Installing the model

```bash
unzip distilbert-agnews.zip -d models/distilbert-agnews
```

The folder must contain at least `config.json` and `model.safetensors`.
The application checks for both on startup.

## Expected layout

```
models/distilbert-agnews/
├── config.json
├── model.safetensors
├── tokenizer_config.json
├── special_tokens_map.json
└── vocab.txt
```

## Where to get the zip

Member 4 produces it at the end of the training notebook. See
`docs/INTEGRATION.md` for the exact code and the handover checklist.

Until it exists, the application runs on a placeholder and says so in the
sidebar, so the interface can still be developed and demonstrated.
