# MedSAM on Tenstorrent p150a: validation

Accuracy check v2 results, every row with its numbers, and the method in plain words: [ACCURACY.md](ACCURACY.md).

Release v0.3 ships the accuracy check v2 evidence (`packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/`) and the reference manifest. The earlier v1 gates, their reference outputs and the goldens are not part of the public release.
Host tests that need those files are reported as skipped, with the missing path in the reason. One exception: with
`MEDSAM_WEIGHTS_DIR` set, `test_api_host.py::test_predict_equals_python_api` fails with `IndexError` until the sample
reference files exist ([SERVING.md](../SERVING.md#sample-reference-files-not-in-this-release)).
