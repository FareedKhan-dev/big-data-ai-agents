# Changes made for publication

These files differ from the copies the study ran. The package is the same code laid out for reading (one statement a
line, a comment above each step), with an equal syntax tree or a proof on real inputs. The other changes remove a
provider's name, a local path, a machine's number or a key's location, and state who did each review. No sealed file
changed, so `python tools/check_seal.py check` passes here as it did in the study.

| File | sha256 in the study | sha256 here |
|---|---|---|
| `data/fixtures/manifest.json` | `671bd89b6bef48dd` | `f8916cef3ad4d93a` |
| `notes/decisions.md` | `52466a99fe92538b` | `b2e9dba806352ed2` |
| `notes/facts_log.md` | `116101affd598e78` | `1cbffbadb39af417` |
| `notes/program_review.md` | `3870ba3e71fcc8a3` | `f464c801717f73be` |
| `refinery/calibrate.py` | `128c948d870a471f` | `628b3f624c1741ee` |
| `refinery/clients.py` | `9ee2509bbf8fb8b0` | `7b12341f8e4d7bc6` |
| `refinery/config.py` | `4e437b1544481d29` | `2ea73801cab3b76d` |
| `refinery/data.py` | `d2b66a3bd0d007e9` | `a4ad7769b47d0a91` |
| `refinery/figures.py` | `443a53f16cc141a4` | `9f51452fefaee1d8` |
| `refinery/gpu.py` | `7ff4641ed10543e6` | `8b44ddb1f5500631` |
| `refinery/kinds.py` | `5c0912184256baef` | `197f7a7c31452762` |
| `refinery/labelling.py` | `521c97989653994a` | `6fbce29be81f5361` |
| `refinery/lake.py` | `462e3b5da81e403d` | `0fd466d8c95cd929` |
| `refinery/lines.py` | `b94010c3dc6af102` | `e8ec48eb2446cd04` |
| `refinery/loop2.py` | `48f30c6ca1e2df1c` | `2591933f82d4ebe2` |
| `refinery/passrun.py` | `77373c6ab550ff0c` | `4f32d36cfec03606` |
| `refinery/population.py` | `3b44629590a4a73d` | `3b7b5e4949f5ee7a` |
| `refinery/programs.py` | `bf3764313d1ef07d` | `9f765ec7328e132d` |
| `refinery/readers.py` | `c9dc5d6a8a48e1b0` | `c01787d009cd7396` |
| `refinery/split.py` | `21134909b34dfc3c` | `28ac9cfa9967c8e6` |
| `refinery/stats.py` | `8b99fff6cb30ed55` | `901ecd98da43bb93` |
| `refinery/threshold.py` | `166e601abbd07fd3` | `ba8b4dd92deff4c7` |
| `refinery/vote.py` | `06a7474d956f9dbf` | `649abd7ec5549b9f` |
| `scripts/exam_gold.py` | `55e14d0d460c2686` | `7060e568bc67556a` |
| `scripts/exam_questions.py` | `f4c6d46bae641916` | `4ed4949879805ab0` |
| `scripts/exam_score.py` | `d6128cb89ef233bb` | `9739c73ef32521ff` |
| `scripts/fetch_fixtures.py` | `1d811c335578a884` | `e601d7d07573bf09` |
| `scripts/fetch_tree.py` | `509d379ea67b5b96` | `ef2053cfdff368a4` |
| `scripts/gpu_ctl.py` | `a3ee3806328ea5a8` | `ec86261996f712c4` |
| `scripts/gpu_watchdog.py` | `9800bd4a1f2ae929` | `057de32009e1a8ef` |
| `scripts/kind_schemas.py` | `338270cb24cac004` | `756bc0a11c3c4bd1` |
| `scripts/loop2.py` | `cda04bf38862252a` | `dfd4898ab9279a9a` |
| `scripts/loop3.py` | `dd07b5942f963558` | `ec02b93a6b224c16` |
| `scripts/pass_summary.py` | `267e260359ea9ed6` | `bb13fd8596f48192` |
| `scripts/review_set.py` | `77ccb6731bc91fd9` | `eee0d328c93a2b4a` |
| `scripts/session_a.py` | `dd6bfb91098a3dba` | `cf79f04b7e529917` |
| `scripts/tier_fill.py` | `dc903764a349b98c` | `f28cf2c2d685fe65` |
| `scripts/wait_stock.py` | `8241882c31e69844` | `b919034d21060ffc` |
| `tests/test_calibrate.py` | `5b8afde94dd426e7` | `1eddf7da1add2195` |
| `tests/test_chain.py` | `79002eb0a8ed9279` | `64052960632e3bcd` |
| `tests/test_gates.py` | `bf9deb200c00b08a` | `63db96e8b5cb45c3` |
| `tests/test_gpu_network.py` | `7d967e6051374659` | `329d3af58b4f7df5` |
| `tests/test_kind_fields.py` | `ad667b0bcba92bd4` | `48118463fa1cff12` |
| `tests/test_kit.py` | `9f61ec7cd5a2b202` | `da9c058aefbe98e2` |
| `tests/test_loop2_driver.py` | `7dda96cf349315d3` | `d1b5b0616ffc250c` |
| `tests/test_session_a_driver.py` | `6b679e8f796d379d` | `c103777024e09bef` |
| `tests/test_tierfill.py` | `69c3a3e3411713ed` | `07dde151808b7b81` |
| `tools/adjudicate.py` | `51e53509d3b4237b` | `a0af5f2bad3cb012` |
| `tools/check_parser_amendment.py` | `8b5c69a71f9b0cc8` | `cf1c2114cc55f38b` |
| `tools/check_routing_gains.py` | `b9df0a0e0fb48a82` | `bffb88b5b3cac3bc` |
| `tools/gold_verdicts.py` | `77147eed61b76a36` | `cc477d677d47caa9` |
| `tools/key_scan.py` | `88dc8658d19cc5c6` | `73d025423f9a1498` |
| `tools/review_aids/schema_findings.py` | `f09679fe8bd50296` | `ab63683aa6e4173d` |
| `tools/review_truth.py` | `3b2454a4910e82fa` | `02e56f33bfd6c700` |
| `vm/chain.py` | `03cc0fe73c300b37` | `68a07ed9e47e2ae5` |
| `vm/export.py` | `f76f4e01e0f0f588` | `32f7a0304a57536c` |
| `vm/gates.py` | `eb8ef919287548b5` | `c2715ac56c3789d6` |
| `vm/gpu_gates.py` | `f21fdb33e5ccc9b1` | `c5115081eeb652a0` |
| `vm/production.py` | `faa5bf052b8b027a` | `fc39bdcceb9136c0` |
| `vm/readers.py` | `7b06bd22c912c564` | `81dcf0c9e0da8048` |
| `vm/setup.sh` | `5e5fc923dae3ba94` | `cf2e8d3578ad8bab` |
| `vm/train_lora.py` | `49cf3834e3bad5ef` | `ea8150012980ba5f` |
| `vm/train_tagger.py` | `22a9192805ef6a7b` | `6e75fe4140edf798` |
| `vm/trial.py` | `8be12a66a3ffbfbe` | `f911f675321fbf13` |
