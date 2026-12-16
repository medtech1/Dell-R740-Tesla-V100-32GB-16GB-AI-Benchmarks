# Running GPT-OSS-120B on a Dell PowerEdge R740 with 32 GB and 16 GB Tesla V100s

**1 × NVIDIA Tesla V100 PCIe 32 GB (PG500-216) in slot 8 + 1 × NVIDIA Tesla V100 PCIe 16 GB (V100-PCIE-16GB) in slot 4.** Combined installed VRAM is 48 GB across two devices.

| Quantity | NVIDIA driver model | PCI vendor/device ID | VRAM | Maximum memory clock | Power limit |
|---|---|---|---:|---:|---:|
| 1 | Tesla PG500-216 | `10de:1df0` | 32 GB | 1107 MHz | 250 W |
| 1 | Tesla V100-PCIE-16GB | `10de:1db4` | 16 GB | 877 MHz | 250 W |

Both cards reported compute capability 7.0 and ECC enabled. The identifiers above come from the driver. Board assembly part numbers were not recorded.

**13 December 2026 · llama.cpp b11998 (78feec062) · single-user inference**

The best configuration in this sweep generated **41.93 ± 0.29 tokens/s** in llama-bench. With a 32,000-token synthetic prompt, llama-server generated **35.96 tokens/s** without truncation. The production router also switched to Qwen3.8-27B and back without restarting.

The most useful finding was how to use the extra VRAM. Moving the 32 GB card from slot 1 to slot 8 put both GPUs on NUMA node 1. With the old settings and CPU binding held on node 0, generation stayed near 24 tokens/s. The larger gains came during subsequent tuning of loading mode, CPU affinity, thread count, expert placement and GPU split.

## Physical GPU installation

![Overhead view of the Dell R740 with two V100s and the vacant right-hand riser](R740_2.JPG)

The rear of the server is at the top of both photos. Both installed GPUs share NUMA node 1.

| Position | Riser | PCIe slot | Card | VRAM |
|---|---:|---:|---|---:|
| Left, black and gold shroud | 3 | 8 | NVIDIA Tesla V100 (PG500-216) | 32 GB |
| Centre, black backplate | 2 | 4 | NVIDIA Tesla V100 (V100-PCIE-16GB) | 16 GB |
| Right | 1 | 1 | Vacant during these benchmarks | — |

![Closer view of the slot 8 and slot 4 cards, risers and auxiliary power leads](R740_1.JPG)

The unused power connector is visible on the right. Any third GPU in slot 1 will be tested separately.

## Machine and placement

- Two Xeon Gold 6252 CPUs, 384 GB DDR4 running at 2400 MT/s, Debian 13, ZFS root
- NVIDIA driver 580.196.07, CUDA toolkit 12.9.86, both GPUs compute capability 7.0
- GPT-OSS-120B MXFP4 GGUF, 116.83 billion parameters, 59.02 GiB file
- R740 runs inference. A separate R640 runs Open WebUI.

| Final slot | GPU | PCI address | nvidia-smi index | CUDA order in router |
|---|---|---|---:|---:|
| 8 | Tesla PG500-216, 32 GB | d8:00.0 | 1 | 0 |
| 4 | Tesla V100-PCIE-16GB | af:00.0 | 0 | 1 |

The 32 GB card originally occupied slot 1 at 3b:00.0 on node 0. The 16 GB card stayed in slot 4. The GPU pair changed from SYS to NODE in the topology matrix. Both links reported PCIe Gen3 x16. This is a result for this machine and riser configuration. Check placement and CPU numbering on each host.

```bash
nvidia-smi --query-gpu=index,name,pci.bus_id,uuid --format=csv
nvidia-smi topo -m
lscpu -e=CPU,CORE,SOCKET,NODE
numactl --hardware
```

The router lists the **32 GB UUID first**. The 7,2 split follows that order. At one-second sampling intervals the smaller GPU often showed 0% utilization and occasionally 38%. Those samples alone cannot measure each GPU's contribution. We used throughput and memory headroom to choose the split.

## What changed performance

All rates below are tokens per second. PP measures prompt processing and TG measures generation. The initial placement comparison used 12 threads, 24 CPU MoE layers, a 5/1 split and automatic loading.

| Run | Slots | CPU and memory node | PP512 | PP2048 | TG128 |
|---|---|---:|---:|---:|---:|
| A | 1 + 4 | 0 | 94.92 | 97.24 | 24.13 |
| A2 | 1 + 4 | 0 | 96.21 | 97.91 | 24.20 |
| C | 4 + 8 | 0 | 94.49 | 96.39 | 24.09 |
| D, warm | 4 + 8 | 1 | 90.85 | 91.51 | 17.97 |
| E, after reboot | 4 + 8 | 1 | 95.49 | 96.65 | 22.32 |

With slots 4 and 8, changing to `-lm none` on node 1 produced 178.05 PP512 and 22.11 TG128. Prompt processing improved substantially. Generation varied across launches. Page placement was a possible contributor, but these runs did not isolate it.

### Expert placement and split

The next comparison kept 20 threads, the 24 selected physical cores on node 1, memory binding to node 1 and `-lm none`. Each row used ten repetitions. The CPU column counts the first N layers whose MoE expert weights stay on the CPU.

| Run | CPU MoE layers | Split | PP512 | PP2048 | TG128 |
|---|---:|---|---:|---:|---:|
| O2 | 24 | 5/1 | 177.11 | 179.51 | 24.07 |
| P | 20 | 5/1 | 201.14 | 203.26 | 22.68 |
| Q | 16 | 5/1 | 226.27 | 228.21 | 34.84 |
| R | 14 | 5/1 | 238.85 | 240.72 | 37.69 |
| S | 14 | 4/1 | 238.60 | 240.61 | 37.80 |
| T | 12 | 4/1 | 256.34 | 258.01 | 38.10 |
| U | 12 | 7/2 | 256.27 | 258.01 | 35.37 |
| V | 11 | 7/2 | **269.91** | **270.87** | **41.93** |

At 12 CPU MoE layers, switching from 4/1 to 7/2 reduced generation speed by 7.2%. Keeping 7/2 and reducing the CPU count to 11 raised it by 18.5%. Test the split and offload count together. A separate three-repetition launch of S returned 33.59 ± 0.18 TG128, so within-run variation understates differences between launches.

An earlier two-16 GB setup reached about 24.6 TG128. The new best result was about 70% faster across configurations. Several variables changed, so this comparison cannot assign that improvement to the card upgrade alone.

## Reproduce run V

Use an idle machine with the model worker unloaded. Replace both UUID placeholders using the inventory above. The CPU list is specific to this R740.

```bash
set -o pipefail
export CUDA_VISIBLE_DEVICES='GPU-<32GB-UUID>,GPU-<16GB-UUID>'
unset GGML_CUDA_P2P
mkdir -p /root/v100-benchmarks
numactl --physcpubind="$(seq -s, 1 2 47)" --membind=1 \
  /opt/llama.cpp-b11998/build-v100/bin/llama-bench \
  -m /opt/llama.cpp/models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf \
  -p 512,2048 -n 128 -r 10 -b 2048 -ub 512 -fa on \
  -sm layer -mg 0 -ctk f16 -ctv f16 -ngl 50 -ncmoe 11 \
  -ts 7/2 -t 20 -lm none -o md 2>&1 |
  tee "/root/v100-benchmarks/$(date +%Y%m%d-%H%M%S)_run-V.log"
```

Confirm the initialization banner lists PG500-216 as CUDA device 0. Run V reported PP512 ±3.65, PP2048 ±1.65 and TG128 ±0.29.

## Production configuration

Replace only the GPT-OSS-120B section in the existing version 1 models.ini. The other five presets retained their model settings. The service-wide CPU binding and device order affect every worker.

```ini
[GPT-OSS-120B]
model = /opt/llama.cpp/models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf
n-gpu-layers = 50
n-cpu-moe = 11
split-mode = layer
tensor-split = 7,2
threads = 20
ctx-size = 32768
parallel = 1
batch-size = 2048
ubatch-size = 512
flash-attn = on
cache-type-k = f16
cache-type-v = f16
load-mode = none
fit = off
load-on-startup = false
```

Drop-in at `/etc/systemd/system/llama-router.service.d/30-gpu-optimization.conf`, with UUIDs redacted. The original service account, device checks and ZFS mount checks remain in place.

```ini
[Service]
Environment="CUDA_VISIBLE_DEVICES=GPU-<32GB-UUID>,GPU-<16GB-UUID>"
ExecStart=
ExecStart=/usr/bin/numactl --physcpubind=1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47 --membind=1 /opt/llama.cpp-b11998/build-v100/bin/llama-server --models-preset /etc/llama-router/models.ini --models-max 1 --models-autoload --host 127.0.0.1 --port 8081 --api-key-file /etc/llama-router/api-keys --no-webui
```

After loading GPT-OSS, numastat showed 19,239.23 MB on node 1 and 69.69 MB on node 0, or 99.64% on node 1. Check the model worker PID from nvidia-smi separately from the router PID.

## Context and production checks

The standalone server on port 8082 used one 32,768-token slot. We repeated a tokenized paragraph to each exact length and sent token IDs to /completion with temperature 0, cache_prompt false, ignore_eos true and n_predict 256. Every row had zero cached tokens and no truncation.

| Prompt tokens | PP tokens/s | TG tokens/s | Prompt + generation time |
|---:|---:|---:|---:|
| 8,192 | 339.53 | 37.60 | 30.91 s |
| 16,384 | 340.03 | 37.17 | 55.04 s |
| 32,000 | 334.07 | 35.96 | 102.88 s |

The longest run left 512 tokens unused. Repeated text measures throughput. Retrieval accuracy requires a separate scored test.

| Production request | Generated tokens | TG tokens/s |
|---|---:|---:|
| GPT-OSS via authenticated router | 298 | 37.50 |
| GPT-OSS final web research response | 1,211 | 39.72 |
| Qwen3.8-27B with MTP | 2,050 | 53.19 |
| GPT-OSS after switching back | 326 | 42.57 |

Open WebUI used web tools during both switches. These rates describe individual generation phases and exclude search time. Qwen accepted 1,253 of 1,592 draft tokens. GPT-OSS reloaded in 21.72 seconds with 20 threads and one 32K slot. The final request ended at 20,271 context tokens without truncation.

Before and after the round trip, GPU usage was 12,960 MiB on the 16 GB card and 31,950 MiB on the 32 GB card. Only **818 MiB** remained on the larger card at those readings. Recheck headroom before increasing context or concurrency.

## Recovery and next experiment

Both snapshots of rpool/ROOT/debian were verified on 13 December 2026.

| Snapshot suffix | Server time | Verified configuration files |
|---|---|---:|
| pre-dual-v100-optimization-20261213 | 15:58 | 5 |
| post-dual-v100-optimization-20261213 | 16:47 | 6 |

The configuration copies live separately under /root/llama-router-backups on the root user's own dataset. Each contains models.ini, the unit, drop-ins, effective service text and SHA256SUMS. The API key file was excluded from those copies. Keep the snapshots and private backups local.

```bash
for phase in pre post; do
  (cd "/root/llama-router-backups/20261213-${phase}-dual-v100-optimization" &&
    sha256sum -c SHA256SUMS) || break
done
```

For a targeted revert, verify the pre-change copy, restore its models.ini and move only 30-gpu-optimization.conf outside the drop-in directory. Verify the unit with systemd-analyze verify, reload systemd and restart llama-router during a maintenance window. This restores the earlier software settings while leaving physical card placement unchanged.

The two-card configuration is the baseline for a separate slot 1 experiment. Record device order, topology, power, prompt throughput and generation speed again before drawing conclusions about a third GPU.


## Qwen4-35B-A3B

15 December 2026 · llama.cpp b13342 · Q4_K_M

Ratios list the larger GPU first. All rates are in tokens/s.

| Split | Prompt 512 | Prompt 2,048 | Generate 128 |
|---|---:|---:|---:|
| 2:1 | 2,210.64 ± 18.96 | 2,937.14 ± 3.10 | 84.66 ± 0.04 |
| 3:1 | 2,197.48 ± 22.86 | 2,745.66 ± 8.05 | 84.70 ± 0.11 |
| 4:1 | 1,896.66 ± 24.39 | 2,522.68 ± 2.92 | 81.09 ± 0.13 |

The 2:1 split processed the 2,048-token prompt 7% faster than 3:1 with nearly identical generation speed.

### Long-context retrieval

I placed verification codes throughout repetitive text and asked the model to return them in order. Each row represents one standalone server request. The server reported prompt and generation rates separately. Elapsed time includes both phases.

| Configured context | Prompt tokens | Codes in order | Prompt tokens/s | Generated tokens/s | Elapsed |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 60,080 | 3/3 | 2,355.26 | 65.15 | 26.46 s |
| 131,072 | 120,107 | 5/5 | 1,790.81 | 58.24 | 69.08 s |
| 262,144 | 240,168 | 9/9 | 1,206.49 | 46.99 | 204.03 s |
| 524,288 | 480,292 | 17/17 | 729.82 | 34.31 | 669.82 s |

The longest request spent 658 seconds processing the prompt and 11.45 seconds generating 394 tokens. The retrieval test measures recall in repetitive text. Document analysis and multi-step reasoning may give different results.
