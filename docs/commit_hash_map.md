# Commit hash map (history rewrite, 2026-12-14)

On 2026-12-14 the history was rewritten only to replace personal e-mail addresses in commit metadata with GitHub noreply addresses, before the repo was made public. File contents are unchanged. Protocols cite the old hashes; this table maps them to the new ones.

| old | new | subject |
|---|---|---|
| `686c88a` | `154c6e2` | Paper: OpenEnded citation corrected (title, authors, arXiv), so762 DOI, no overfull lines |
| `171fa11` | `127f70d` | Paper: mapping-B RMSE 1.07 (was 1.08); number audit against logs |
| `4d41bc4` | `547acbb` | Paper clean-up: new framing (three target sets + open model), Further test sets section, overview figure, data handling |
| `1b70221` | `b261f98` | ICNALE: SM audio voice-altered (Ishikawa); limitation logged |
| `29d7748` | `bd57f6b` | Paper: abstract and conclusion cover ICNALE and the open model |
| `54a09cf` | `fa1dd67` | Merge open-model protocol and scripts (Daniyal) |
| `fe13f20` | `6c420cf` | Paper: what open data buys (open-model O1-O4) |
| `223ed12` | `f2ae6cb` | Open model O1-O4 results: 0.32-0.54, worse than T+W+F everywhere (as expected), CI above 0 on all sets |
| `e655dac` | `a71273d` | Open model: addendum A (descriptive W vs W, W+F+P vs W+F, CI vs 0) frozen before any O1-O4 output; scoring script |
| `79e7274` | `f1c68cf` | ICNALE label-source split: no difference between tested and VST-only learners |
| `dd72ae4` | `4c75819` | Paper: ICNALE results and S&I telephone-channel check |
| `fdfb607` | `07978ed` | ICNALE results logged: headline rho 0.386, all models comparable to text |
| `10ec47d` | `e62fb8e` | ICNALE scoring script (as frozen) |
| `bfa027f` | `e999f5a` | Kaggle ICNALE cell: batched candidates, 2 GPUs, resumable |
| `08134fc` | `e36e943` | Kaggle cell for ICNALE text scoring |
| `89e2bfe` | `446e363` | Open model v1: training/prediction scripts, O0 result and package hash in the results log |
| `b2fd374` | `905eaa0` | Freeze open-model protocol (speechocean762 only, W/F/P towers + ridge stack) before any training |
| `2d6638a` | `85f9cbf` | ICNALE: rest-of-chain script with ASR watchdog |
| `3ae3791` | `1e3c425` | ICNALE deviation: ASR with mlx-whisper small (GPU, greedy) for time; logged before any output |
| `11a29b4` | `c82d22c` | run_icnale.sh: restart WavLM extraction every 300 files (MPS memory growth) |
| `a9e1188` | `4177293` | run_icnale.sh: WavLM then ASR sequentially |
| `3c99e4f` | `d366857` | ICNALE: --kind icnale for WavLM/fluency, blind item lists, overnight run script |
| `b1aeeca` | `e04a785` | S&I channel check: telephone costs P (-0.056), W and stacks unaffected |
| `3c30eb6` | `d8aa6ac` | Channel-check run script |
| `27830f5` | `f9312f9` | Freeze ICNALE protocol; telephone-channel simulation for the S&I channel check |
| `6260ae9` | `f48ff54` | ICNALE draft: measured bandwidth (mostly telephone, varies by country) |
| `e24ea47` | `c6b3107` | ICNALE draft: recording channel (telephone; PAK_090-100 lab), bandwidth check pre-specified |
| `1dba505` | `30c1228` | OpenEnded R3: T+W+F+P better than T+W+F (+0.015); Qwen alone 0.579 |
| `ccd63b4` | `0617156` | Chen examiner-stripped rescoring: Spearman 0.828 (ranking not inflated by examiner speech) |
| `e1c72be` | `53b7e77` | ICNALE draft: label source (no TOEIC-S; level primary), telephone channel, morphing pending |
| `aeb1376` | `e91bad4` | Merge pull request #2 from baipeissov/icnale-manifest |
| `c11d212` | `c32bf2f` | ICNALE draft: data counts (0 incomplete speakers), exclude TWN_080/090 label conflict, ENS descriptive |
| `0c2e5e1` | `834e84d` | icnale_manifest: --level-conflict flag for speakers with two levels across files |
| `6521e99` | `04f6632` | Paper: L2-ARCTIC GOP validation |
| `1c768a1` | `518c423` | L2-ARCTIC: GOP tracks annotated phone errors (rho -0.32 utterance, -0.53 speaker) |
| `b8d3aa8` | `688186e` | Paper: WavLM-large comparison |
| `3086a00` | `7de0529` | WavLM-large results: S&I better (+0.022), OpenEnded audio better (+0.018), Chen comparable |
| `54be1f0` | `c63e005` | Freeze WavLM-large protocol; overnight chain; ASR --model option |
| `9b52b5a` | `8846890` | OpenEnded per-dimension results; L2-ARCTIC run chain |
| `4dd5e53` | `98d5b53` | Freeze L2-ARCTIC GOP validation protocol (before any L2-ARCTIC data processed) |
| `6e92307` | `8a69f31` | Merge pull request #1 from baipeissov/icnale-manifest |
| `1bc575d` | `9d57ded` | Paper: pronunciation tower and OpenEnded results |
| `d33fe70` | `468790c` | Kaggle cell for OpenEnded R3 (Qwen, blind manifest) |
| `224f7e1` | `41dec45` | Pronunciation: pre-registered OpenEnded R1/R2 and Chen R1-R3 results |
| `904a5e1` | `fc40c5c` | OpenEnded support in WavLM/fluency extraction; overnight pronunciation feature chain |
| `8b5f20b` | `858985c` | Track chen_scatter_A.pdf (paper builds from a clean clone) and the ICNALE draft protocol; usable = at least 10 s |
| `cc669fd` | `b7e337e` | Fix duplicate bib entries and README main mapping (A), per Daniyal's review |
| `0cbff17` | `25b8a58` | Add blinded ICNALE-SM manifest builder |
| `bd8b9c8` | `15b996f` | Pronunciation tower on S&I: H1 comparable (+0.002); P alone 0.545 |
| `4d4e450` | `2135310` | gitignore: allow frozen pronunciation protocol |
| `805c6cc` | `878edec` | Freeze pronunciation protocol (OpenEnded as main out-of-domain test; S&I dev+eval; head outputs only) |
| `cfdc20f` | `e92601a` | Pronunciation head on speechocean762 (GOP validation before freezing) |
| `febcbe2` | `b57bce2` | Post hoc (Banno review): per-part BERT graders on Chen and IELTS-CEFR mapping D |
| `f353c5a` | `ea75477` | Pronunciation smoke-test code, draft protocol, and checked noexam Kaggle cell |
| `75cfe44` | `9f85bf7` | Abstract: own network result |
| `2ee28f0` | `daf95aa` | Own model: seed-stability note |
| `4c794ba` | `20fb3ae` | Own model full-data Chen result: transfers (comparable); withdraw earlier interpretation |
| `f1553b1` | `5ee04ea` | Own model scale-up: addendum A written before Chen scoring |
| `e0438c9` | `090272e` | Exploratory reverse transfer S&I audio head -> speechocean762 |
| `5c1ebc6` | `420a75b` | Chen protocol: log post-hoc calibration analysis and planned rescoring |
| `748edfd` | `0fcc10d` | Post-hoc calibration-sample-size analysis; correct Discussion |
| `886eb12` | `ca503a8` | Cluster bootstrap check on S&I claims |
| `714855c` | `55ea08d` | Leave-one-part-out analysis; soften own-model transfer interpretation |
| `59fe15e` | `f409d55` | Paper: own jointly trained network (negative transfer result) |
| `7c4dc3d` | `eb6c9a4` | Own model: log frozen Chen result (does not transfer) and post-hoc diagnostics |
| `8febc6f` | `8cc8c58` | Freeze own-model (SIMM audio+fluency) protocol before Chen scoring; own model, stack and text-embed scripts |
| `6c74144` | `8ad8abc` | bib: full WavLM author list and DOI |
| `70f550f` | `1980990` | Paper draft: why-it-transfers section, audio/fusion results, mapping A as corrected main, examiner-speech limitation |
| `43157ef` | `48c59ba` | Freeze multi-corpus (speechocean762) protocol before Chen scoring |
| `47dad74` | `3a9ae39` | speechocean762: WavLM stats extraction and per-target heads (exploratory, S&I transfer only) |
| `52fdc48` | `1580e83` | De Jong composite (post hoc, logged) and protocol deviation entry |
| `90f2dbe` | `9ec77d3` | Audio protocol: deviation log after Chen and eval runs |
| `10f1f25` | `b584147` | Freeze PROTOCOL_audio_frozen.md before any Chen scoring; track tests |
| `730bc81` | `1af047c` | Freeze audio+fusion protocol before Chen scoring (WavLM-base-plus, head hparams chosen on S&I dev) |
| `dd4a813` | `854bd39` | Knill review: per-part/length analysis, BERT baseline runner, mapping A flag |
| `a64e690` | `c249463` | paper draft v2 |
| `32b913a` | `7d74c66` | Protocol: log exploratory band-subset check |
| `7b3572a` | `5b278e9` | Protocol: log skipped turbo robustness check |
| `55390ab` | `5c21336` | Chen: use teammate's learner classification (45 learners, bands 5.0-8.0); log data update in protocol |
| `8473ed1` | `0c8cea1` | Add Chen ASR (faster-whisper small) and ASR length/loop checker; refresh README |
| `20b3429` | `892c472` | frozen before Chen |
