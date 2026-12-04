# Distributed OCR Pipeline

**Authors: Aguarin, T. A. & Cabato, M. D.**

## CSC611M Machine Project 2. 
The OCR pipeline from Machine Project 1 extended into a distributed system wherein one **master node** hands out images over the network, and two or more **worker nodes** preprocess them, run Tesseract, and send the text back. The master writes every result to one CSV.

Nodes talk only through [Pyro5](https://pyro5.readthedocs.io/) remote calls rather than shared memory or storage.

## How it works

```text
                     MASTER (server0)
   ┌───────────────────────────────────────────────┐
   │ list images → TaskTracker → collect → CSV     │
   │               pending / in progress / done    │
   └──────▲──────────────┬───────────────▲─────────┘
   result │        image │ image         │ result
   ┌──────┴───────┐      │       ┌───────┴──────┐
   │ WORKER node  │◄─────┘──────►│ WORKER node  │
   │ n_workers    │              │ n_workers    │
   │ processes    │              │ processes    │
   └──────────────┘              └──────────────┘
       server1                       server2
```

1. The master lists the images, marks them all *pending*, and publishes an `ImageQueue` object on its port.
2. Each worker node starts `n_workers` processes. Each process opens its own Pyro5 proxy to the master and calls `register`.
3. A worker process calls `get_task`. The master moves one image to *in progress* (with a 3 s timeout) and returns its file bytes.
4. The worker decodes the bytes, preprocesses, runs Tesseract, times it, and calls `submit_result`. The master marks the image *done* and writes one CSV row.
5. When every image is done, `get_task` answers **stop**. Workers call `unregister` and exit, and the master closes once all have unregistered.

### Fault tolerance

- An image handed out must come back within `TIMEOUT_SECONDS` (3 s, about 20× our slowest image). If its worker crashed, disconnected or froze, the image goes back to the front of the pending queue on the next request and is given to another worker.
- A late result for an image that is already done is ignored, so each image appears once in the CSV.
- When nothing is pending but images are still in progress, workers get **wait** and ask again after `RETRY_WAIT_S` (0.3 s), so they are still around to pick up reassigned images.
- Workers find out the run is over by asking, so the master returns "stop" to each worker's next get_task. Each worker then calls unregister and exits. The master shuts down once every worker has unregistered, or after SHUTDOWN_GRACE_S (3 s) if a worker died and never will.

### Synchronization on the master

Pyro5 runs each worker's calls in its own thread on the master. Three locks protect the shared state:

| Lock | Protects |
| --- | --- |
| `TaskTracker._lock` | pending / in-progress / done, the timeouts, the run timer |
| `ImageQueue._write_lock` | the CSV writer and its sequential ids |
| `ImageQueue._workers_lock` | the set of registered workers |


## Project layout

| Path | Purpose |
| --- | --- |
| `master.py` | entry point for the master node |
| `worker.py` | entry point for a worker node |
| `master_config.txt` | `image_dir`, `port` |
| `worker_config.txt` | `master_host`, `master_port`, `n_workers` |
| `distributed/config.py` | loads both config files |
| `distributed/protocol.py` | shared Pyro5 object id, URI builder, reply statuses, bytes helper |
| `distributed/task_tracker.py` | pending / in progress / done, timeouts, exactly-once |
| `distributed/master.py` | `ImageQueue` remote object, Pyro5 daemon, shutdown |
| `distributed/worker.py` | worker processes: fetch, OCR, submit |
| `ocr_pipeline/` | image listing, preprocessing, Tesseract, CSV writer, accuracy (MP1) |
| `scripts/prepare_dataset.py` | extracts `data/raw/dataset.zip` into `data/images` |
| `main.py`, `config.txt` | MP1 single-machine version |

## Requirements

- Python 3.10 or newer
- Tesseract OCR (`apt install tesseract-ocr` on Ubuntu, `winget install UB-Mannheim.TesseractOCR` on Windows)
- Python packages in `requirements.txt`: Pillow, pytesseract, Pyro5

The bundled model `models/tessdata/eng.traineddata` is used automatically if present.

## Configuration

`master_config.txt` (master only):

```ini
image_dir=data/images
port=5000
```

`worker_config.txt` (each worker node):

```ini
master_host=10.20.201.45
master_port=5000
n_workers=2
```

- `master_host` is the master's address as seen from the workers. 
- `master_port` must match the master's `port`.
- `n_workers` is the number of worker processes on that node.

## Deploying to the nodes

Our cluster is three Ubuntu 24.04 containers (2 vCPU, 4 GB RAM each) on the DLSU CCS cloud:

| Node | Container | Internal IP |
| --- | --- | --- |
| master | `csc611m-04-server0` | 10.20.201.45 |
| worker | `csc611m-04-server1` | 10.20.201.46 |
| worker | `csc611m-04-server2` | 10.20.201.47 |

On **every** node:

```bash
cd ~
git clone -b distributed-ocr https://github.com/marxandreadiane/MSOPESY-Parallel-Programming.git ocr-pyro
cd ocr-pyro
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On the **master** only, extract the images:

```bash
.venv/bin/python scripts/prepare_dataset.py
ls data/images | wc -l        # 101 (100 images + labels.txt)
```

On each **worker**, remove the dataset so only the master has the images, and check the config:

```bash
rm -rf data
cat worker_config.txt         # master_host=10.20.201.45
```

## Run

Start the master first, then the workers:

```bash
# master node
cd ~/ocr-pyro && .venv/bin/python master.py

# each worker node
cd ~/ocr-pyro && .venv/bin/python worker.py
```

Master output:

```text
=== Distributed OCR: master ===
master listening on port 5000 with 100 images
[master] worker joined: csc611m-04-server1-1/pid1234
...
[master] all images done
[master] images reassigned after a worker failure: 0
all images done in ... s
output: .../outputs/ocr_results.csv
```

The reported time runs from the first image handed out to the last image completed. It does not include waiting for workers to start or the shutdown wait.

To copy the results to another computer:

```powershell
scp <master>:/root/ocr-pyro/outputs/ocr_results.csv outputs\ocr_results_cluster.csv
```

## Output

`outputs/ocr_results.csv` has one row per image:

| Column | Meaning |
| --- | --- |
| `id` | sequential number, assigned by the master |
| `filename` | image name |
| `text` | recognized text |
| `processing_ms` | time on the worker node for that image (decode + preprocess + OCR), in milliseconds |

## Testing Runs (for average seconds over 5 runs)

#### One Worker Node

Run this under the Master Node:
```
cd ~/ocr-pyro && mkdir -p logs
for i in 1 2 3 4 5 6; do
  echo "=== n=1 run $i ==="
  .venv/bin/python -u master.py | tee logs/n1_run$i.log
  cp outputs/ocr_results.csv outputs/n1_run$i.csv
  sleep 3
done
```

Then run this in one of the worker nodes:
```
cd ~/ocr-pyro && while true; 
do .venv/bin/python worker.py; sleep 1; 
done
``` 

After all runs have been finished in the master node, do Ctrl + C to stop the loop in the worker node. For each run, the master node would print this after all images had been printed. 

![alt text](image.png)

#### Two Worker Nodes

Run this under the Master Node:
```
for i in 1 2 3 4 5 6; do
  echo "=== n=2 run $i ==="
  .venv/bin/python -u master.py | tee logs/n2_run$i.log
  cp outputs/ocr_results.csv outputs/n2_run$i.csv
  sleep 3
done

```
Then run the same command from the One Worker Node in both servers that represent the worker nodes. 

```
cd ~/ocr-pyro && while true; 
do .venv/bin/python worker.py; sleep 1; 
done
```

When master node finishes, enter Ctrl + C in both worker nodes to end the loop.

![alt text](image-1.png)


#### Two Worker Nodes with Fault Tolerance

Run this for Master Node:
```
cd ~/ocr-pyro && .venv/bin/python master.py
```

Run this for Worker 2
```
cd ~/ocr-pyro && .venv/bin/python worker.py
```

Run this for Worker 1 a few sseconds after Worker 2 (to be killed)
```
cd ~/ocr-pyro && .venv/bin/python worker.py & sleep 2; 
pkill -9 -f "python worker.py"
```

This should check whether if Worker 2 would get those images that failed to be loaded in the OCR when the first server (worker) got killed. 

**Master Node output**
![alt text](image-3.png)

**Worker 1 Killed**
![alt text](image-4.png)

**Worker 2 Continued**
![alt text](image-5.png)

Note how images 76 and 77 are done (reassigned) in server 2 since it got "cut off" from server 1 after it got killed. 

## Results

| Run | Rows | Duplicates | Char accuracy |
| --- | --- | --- | --- |
|Cluster, 1 worker node x 2 processes | 100 | 0 | 96.8% |
| Cluster, 2 worker nodes × 2 processes | 100 | 0 | 96.8% |
| Cluster, server2 stopped mid-run (2 images reassigned) | 100 | 0 | 96.8% |

Accuracy is `1 - edit distance / label characters` against `labels.txt`. The project requires at least 50% which is successfully achieved.

Check a CSV's accuracy:

```powershell
python -c "from ocr_pipeline.accuracy import load_labels, score, format_accuracy; print(format_accuracy(score('outputs/ocr_results.csv', load_labels('data/images/labels.txt'))))"
```

## Benchmarks

Speedup and efficiency with 1 and 2 worker nodes, same `n_workers` on every node:

- speedup `S = T1 / Tn`
- efficiency `E = S / n`

Results for each run for both conditions where 
- T1 = 1 worker nodes
- T2 = 2 worker nodes

![alt text](image-2.png)

---
Based on the results, it can be seen how the speedup from 1 worker node to 2 worker nodes is almost double (1.95). This indicates that the system achieves near-linear scalability, meaning that doubling the number of worker nodes nearly doubles the processing speed. The 0.98 efficiency also shows that the workload is distributed effectively, with very little performance loss due to parallelization overhead.

## Single-machine version (MP1)

The original parallel pipeline still runs on one computer:

```powershell
python main.py
```

It reads `config.txt` (`image_dir`, `n_workers`) and writes `outputs/ocr_results.csv`.
