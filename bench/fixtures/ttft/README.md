# Serve TTFT frozen corpus

This directory holds fixed inputs for external TTFT scenarios. The runner reads files, checks
identities, encodes media, and sends requests without loading a tokenizer, generating images, or
calling a token-count API during timing.

[manifest.json](manifest.json) maintains file paths, hashes, prompt token counts, shared positions,
and media facts. These token facts come from the declared Qwen3.6-family tokenizer/template and do
not apply to every registered model.

Independent long requests diverge in early source content to distinguish private working sets from
accidental shared hits; multi-turn and two-group working sets use rewrite rules declared in `cases`.
Images are deterministically generated content, while heavy inputs separately cover valid media
preparation and rejections that exceed the envelope. Exact files and sizes are governed by the
manifest without maintaining a duplicate list here.

Rebuild only when the workload contract changes, using an explicit local tokenizer:

```bash
python tools/bench/ttft/build_fixtures.py --tokenizer /path/to/local/tokenizer
python tools/bench/ttft/build_fixtures.py --check
```

`--check` does not load a tokenizer. See [TTFT documentation](../../../tools/bench/ttft/README.md)
for measurement boundaries and resource interpretation.
