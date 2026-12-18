# Commit hash map (history rewrites, 2026-12-14 and 2026-12-18)

The history was rewritten twice, before and just after the repo was made public: on 2026-12-14 to replace personal e-mail addresses in commit metadata with GitHub noreply addresses, and on 2026-12-18 to remove tool co-author trailers from commit messages. File contents are unchanged. Protocols cite the old hashes; this table maps them to the new ones.

| old | new | subject |
|---|---|---|
| `686c88a` | `57281dd` | Paper: OpenEnded citation corrected (title, authors, arXiv), so762 DOI, no overfull lines |
| `171fa11` | `97dfd3c` | Paper: mapping-B RMSE 1.07 (was 1.08); number audit against logs |
| `4d41bc4` | `d8570f2` | Paper clean-up: new framing (three target sets + open model), Further test sets section, overview figure, data handling |
| `1b70221` | `ecaa256` | ICNALE: SM audio voice-altered (Ishikawa); limitation logged |
| `29d7748` | `c6f8155` | Paper: abstract and conclusion cover ICNALE and the open model |
| `54a09cf` | `1de9e82` | Merge open-model protocol and scripts (Daniyal) |
| `fe13f20` | `5fb0233` | Paper: what open data buys (open-model O1-O4) |
| `223ed12` | `0dd38e2` | Open model O1-O4 results: 0.32-0.54, worse than T+W+F everywhere (as expected), CI above 0 on all sets |
| `e655dac` | `cb75c9e` | Open model: addendum A (descriptive W vs W, W+F+P vs W+F, CI vs 0) frozen before any O1-O4 output; scoring script |
| `79e7274` | `2e57b8e` | ICNALE label-source split: no difference between tested and VST-only learners |
| `dd72ae4` | `10ec3f4` | Paper: ICNALE results and S&I telephone-channel check |
| `fdfb607` | `6a3c07f` | ICNALE results logged: headline rho 0.386, all models comparable to text |
| `10ec47d` | `8d9d2ea` | ICNALE scoring script (as frozen) |
| `bfa027f` | `d5c8259` | Kaggle ICNALE cell: batched candidates, 2 GPUs, resumable |
| `08134fc` | `e2c71bf` | Kaggle cell for ICNALE text scoring |
| `89e2bfe` | `9bda545` | Open model v1: training/prediction scripts, O0 result and package hash in the results log |
| `b2fd374` | `da7b96b` | Freeze open-model protocol (speechocean762 only, W/F/P towers + ridge stack) before any training |
| `2d6638a` | `c595f12` | ICNALE: rest-of-chain script with ASR watchdog |
| `3ae3791` | `71ed96d` | ICNALE deviation: ASR with mlx-whisper small (GPU, greedy) for time; logged before any output |
| `11a29b4` | `38355d1` | run_icnale.sh: restart WavLM extraction every 300 files (MPS memory growth) |
| `a9e1188` | `590528b` | run_icnale.sh: WavLM then ASR sequentially |
| `3c99e4f` | `2302ff0` | ICNALE: --kind icnale for WavLM/fluency, blind item lists, overnight run script |
| `b1aeeca` | `4f7dd60` | S&I channel check: telephone costs P (-0.056), W and stacks unaffected |
| `3c30eb6` | `0d3aac3` | Channel-check run script |
| `27830f5` | `1c2a4ad` | Freeze ICNALE protocol; telephone-channel simulation for the S&I channel check |
| `6260ae9` | `443f3f7` | ICNALE draft: measured bandwidth (mostly telephone, varies by country) |
| `e24ea47` | `a0670a2` | ICNALE draft: recording channel (telephone; PAK_090-100 lab), bandwidth check pre-specified |
| `1dba505` | `abd8157` | OpenEnded R3: T+W+F+P better than T+W+F (+0.015); Qwen alone 0.579 |
| `ccd63b4` | `d978371` | Chen examiner-stripped rescoring: Spearman 0.828 (ranking not inflated by examiner speech) |
| `e1c72be` | `ac6dc73` | ICNALE draft: label source (no TOEIC-S; level primary), telephone channel, morphing pending |
| `aeb1376` | `c752d0b` | Merge pull request #2 from baipeissov/icnale-manifest |
| `c11d212` | `9d437c5` | ICNALE draft: data counts (0 incomplete speakers), exclude TWN_080/090 label conflict, ENS descriptive |
| `0c2e5e1` | `3eea576` | icnale_manifest: --level-conflict flag for speakers with two levels across files |
| `6521e99` | `8f8ded4` | Paper: L2-ARCTIC GOP validation |
| `1c768a1` | `ce6881f` | L2-ARCTIC: GOP tracks annotated phone errors (rho -0.32 utterance, -0.53 speaker) |
| `b8d3aa8` | `4cb0600` | Paper: WavLM-large comparison |
| `3086a00` | `669ed9e` | WavLM-large results: S&I better (+0.022), OpenEnded audio better (+0.018), Chen comparable |
| `54be1f0` | `05ecb3f` | Freeze WavLM-large protocol; overnight chain; ASR --model option |
| `9b52b5a` | `db2204f` | OpenEnded per-dimension results; L2-ARCTIC run chain |
| `4dd5e53` | `da47348` | Freeze L2-ARCTIC GOP validation protocol (before any L2-ARCTIC data processed) |
| `6e92307` | `7129481` | Merge pull request #1 from baipeissov/icnale-manifest |
| `1bc575d` | `f8e4976` | Paper: pronunciation tower and OpenEnded results |
| `d33fe70` | `bbbf719` | Kaggle cell for OpenEnded R3 (Qwen, blind manifest) |
| `224f7e1` | `53d7044` | Pronunciation: pre-registered OpenEnded R1/R2 and Chen R1-R3 results |
| `904a5e1` | `a9b2338` | OpenEnded support in WavLM/fluency extraction; overnight pronunciation feature chain |
| `8b5f20b` | `a41f8eb` | Track chen_scatter_A.pdf (paper builds from a clean clone) and the ICNALE draft protocol; usable = at least 10 s |
| `cc669fd` | `2d3146f` | Fix duplicate bib entries and README main mapping (A), per Daniyal's review |
| `0cbff17` | `ebfff86` | Add blinded ICNALE-SM manifest builder |
| `bd8b9c8` | `b63cfd8` | Pronunciation tower on S&I: H1 comparable (+0.002); P alone 0.545 |
| `4d4e450` | `3f45999` | gitignore: allow frozen pronunciation protocol |
| `805c6cc` | `cfed896` | Freeze pronunciation protocol (OpenEnded as main out-of-domain test; S&I dev+eval; head outputs only) |
| `cfdc20f` | `ef49c3c` | Pronunciation head on speechocean762 (GOP validation before freezing) |
| `febcbe2` | `633c5e0` | Post hoc (Banno review): per-part BERT graders on Chen and IELTS-CEFR mapping D |
| `f353c5a` | `f3876f3` | Pronunciation smoke-test code, draft protocol, and checked noexam Kaggle cell |
| `75cfe44` | `42c49fc` | Abstract: own network result |
| `2ee28f0` | `cb19615` | Own model: seed-stability note |
| `4c794ba` | `c76ea47` | Own model full-data Chen result: transfers (comparable); withdraw earlier interpretation |
| `f1553b1` | `a77caf8` | Own model scale-up: addendum A written before Chen scoring |
| `e0438c9` | `bfcc347` | Exploratory reverse transfer S&I audio head -> speechocean762 |
| `5c1ebc6` | `3e634ff` | Chen protocol: log post-hoc calibration analysis and planned rescoring |
| `748edfd` | `b767852` | Post-hoc calibration-sample-size analysis; correct Discussion |
| `886eb12` | `9043ee7` | Cluster bootstrap check on S&I claims |
| `714855c` | `c0645c7` | Leave-one-part-out analysis; soften own-model transfer interpretation |
| `59fe15e` | `750db1c` | Paper: own jointly trained network (negative transfer result) |
| `7c4dc3d` | `ecd2ce2` | Own model: log frozen Chen result (does not transfer) and post-hoc diagnostics |
| `8febc6f` | `e658357` | Freeze own-model (SIMM audio+fluency) protocol before Chen scoring; own model, stack and text-embed scripts |
| `6c74144` | `be28634` | bib: full WavLM author list and DOI |
| `70f550f` | `4466a61` | Paper draft: why-it-transfers section, audio/fusion results, mapping A as corrected main, examiner-speech limitation |
| `43157ef` | `2352bff` | Freeze multi-corpus (speechocean762) protocol before Chen scoring |
| `47dad74` | `12d905a` | speechocean762: WavLM stats extraction and per-target heads (exploratory, S&I transfer only) |
| `52fdc48` | `9b06654` | De Jong composite (post hoc, logged) and protocol deviation entry |
| `90f2dbe` | `e4fc18b` | Audio protocol: deviation log after Chen and eval runs |
| `10f1f25` | `955589d` | Freeze PROTOCOL_audio_frozen.md before any Chen scoring; track tests |
| `730bc81` | `c7bbd2a` | Freeze audio+fusion protocol before Chen scoring (WavLM-base-plus, head hparams chosen on S&I dev) |
| `dd4a813` | `99dcb07` | Knill review: per-part/length analysis, BERT baseline runner, mapping A flag |
| `a64e690` | `3bc2e0e` | paper draft v2 |
| `32b913a` | `c46d64c` | Protocol: log exploratory band-subset check |
| `7b3572a` | `6907f53` | Protocol: log skipped turbo robustness check |
| `55390ab` | `cb47b0d` | Chen: use teammate's learner classification (45 learners, bands 5.0-8.0); log data update in protocol |
| `8473ed1` | `0556e3a` | Add Chen ASR (faster-whisper small) and ASR length/loop checker; refresh README |
| `20b3429` | `c7445e7` | frozen before Chen |
