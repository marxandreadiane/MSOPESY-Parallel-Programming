# MP2 Distributed OCR

Spec: [CSC611M-MP2-Distributed-OCR-Pipeline.pdf](CSC611M-MP2-Distributed-OCR-Pipeline.pdf)

## Files to work on

| File | Purpose |
| --- | --- |
| `distributed/config.py` | load `master_config.txt` and `worker_config.txt` |
| `distributed/protocol.py` | shared Pyro5 names: object ID, URI builder, image bytes encoding |
| `distributed/task_tracker.py` | pending / in progress / completed, reassignment on failure |
| `distributed/master.py` | image queue server, result collection, CSV writer, shutdown |
| `distributed/worker.py` | N worker processes per node: fetch, preprocess, OCR, send result |
| `master.py`, `worker.py` | entry points |
| `master_config.txt`, `worker_config.txt` | sample configs |
| `scripts/benchmark_distributed.py` | speedup and efficiency table |

## Existing files to update

- `ocr_pipeline/preprocess.py`
- `ocr_pipeline/results.py`


## Rubric checklist

- [ ] master + at least 2 worker nodes on separate machines/containers
- [ ] all work goes through the master's image queue
- [ ] each image exactly once in `ocr_results.csv` (id, filename, text, processing_ms)
- [ ] failed worker's images reassigned (demo by stopping a worker node mid-run)
- [ ] all nodes shut down cleanly
- [ ] at least half of the characters recognized
- [ ] benchmarks with S = T1/Tn and E = S/n, optimal config identified
- [ ] deliverables: source zip, output CSV, PPT
