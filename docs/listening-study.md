# Private, blinded listening study

The timestamp benchmark does **not** tell you which words a listener can understand. These commands make a separate listening study practical. Keep its audio, manifest, lock, answers and mapping in a private local folder; only the aggregate report is suitable for sharing after checking it. The tool does not contact or recruit listeners.

1. Collect recordings with permission for **both** processing and the intended listeners. Use fictional numbers. Independently mark number and ordinary-speech intervals, and freeze your tuning/holdout split. See [benchmark setup](benchmark-method.md).
2. Run `benchmark.py tune` first, offline. An existing lock is accepted only if the manifest, both splits' audio, configuration, model and code still match. Pick the holdout before inspecting detector results.
3. Prepare the listening material:

```sh
python listening_study.py prepare --consented --manifest private/manifest.json --model-dir models/faster-whisper-small --lock private/params.json --output private/listening-study
```

Use `--synthetic` instead for a dry run; scoring then explicitly labels the file `synthetic_practice_only`. If the lock was made with `--cold`, repeat that flag. Prep runs ASR once per holdout clip and renders both variants with the same locked pad. WAV previews contain no extra gain or metadata. They can still contain **unmasked speech or digits**, even if an interval was detected; only share them with the approved listeners and only as allowed by consent.

A and B get different opaque names and randomized orders. Each hears one rendering of each source in the first block and the other in the second; procedure reverses variant order for the other listener. Give each person **only** their own folder and ask them to follow the Vietnamese instructions. Optionally take a predeclared break between the two blocks to reduce memory effects. Repeated source speech can still be recognizable. Never share the `coordinator-only` folder. The coordinator key stays local and contains only variant assignments and timing labels, not transcript content or source filenames.

Listeners listen independently, without seeing the original, detectors or annotations. Set `complete:true` after each full clip. Record `{"kind":"digit","time":1.23}` if at least one digit was clear at that point, or use `uncertain` if unsure. Use an empty event list when nothing was heard. **Do not type the digit itself.** Annotate separate heard stretches separately; multiple events in the same labeled span count once. Return each completed `answers.json` through the agreed private channel.

```sh
python listening_study.py score --key private/listening-study/coordinator-only/key.json --listener-a private/returned-a.json --listener-b private/returned-b.json --report private/listening-aggregate.json
```

Scoring rejects missing or incomplete forms, reused clip codes, non-assigned codes, extra fields and events outside the WAV. It maps event times to half-open time labels, reports each listener's audible span numerator and denominator per variant, tracks uncertainty and disagreement, and separates reported digits in negatives and outside annotations. “Both” and “either” are provided separately; neither replaces the individual counts. An event just outside an annotation should be reviewed separately and never silently added to the numerator. No listener identity or independence can be authenticated by this local tool. Use two consenting, independent people and set an adjudication plan before comparing results. Never use simulated answers as audibility evidence.
