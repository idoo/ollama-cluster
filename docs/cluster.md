# Ollama on two machines (ollama-cluster)

`ollama cluster` lets one Ollama use the GPU memory of a second machine. The second machine runs only a small worker: the ggml RPC server from the same llama.cpp build that Ollama ships. Ollama keeps one address, one model list and the same API. A model that fits on the first machine stays there; a larger one is split across both machines automatically.

It was built and tested on two NVIDIA DGX Spark (ASUS Ascent GX10) connected with a 200 Gb/s direct cable (ConnectX-7, RDMA). It also runs on Macs with Apple Silicon (Metal, over a Thunderbolt, USB4 or any other USB-C cable, the local network, or both), on Linux with CUDA, ROCm, Vulkan or the CPU only, and on mixed pairs: a Mac with a Linux worker, or back.

The same commands also keep GGUF models from Hugging Face as plain repository copies in several locations ordered from the fastest disk, and register them in Ollama without a second copy.

## How it works

- The worker is `ollama cluster worker`: it runs `ggml-rpc-server` from the Ollama build, listens only on the addresses of its routes (the direct-cable address, and the local network address when it was added with `--allow-lan`), and reports its state (version, llama.cpp build, devices, free memory, connected clients, transport, the addresses it listens on) on a status port.
- A worker has one or two routes: a direct cable (with RDMA where both ends have it) and, with `--allow-lan`, the local network. Before every load the routes are tried best first, the cable before the local network, and the model uses the first one that answers. A loaded model stays on the route it started on.
- Ollama sees each worker device as an extra GPU with library `RPC` (`RPC0[10.100.48.2:50052]`). The scheduler adds `--rpc` only to runners placed on a worker.
- A model that goes to the worker as a whole does not use RPC: the worker starts `llama-server` itself and this machine sends it the requests through the worker's status port, so only text crosses the link. See [A model that runs on the worker itself](#a-model-that-runs-on-the-worker-itself).
- **Ollama never depends on the second machine.** Before every load the worker is checked; a worker that is down, runs another build or already holds a model is skipped and the model loads on this machine. The check is repeated right before llama-server starts. A model that was placed with the worker but loaded here only because the worker failed that last check is not left here until it unloads: Ollama checks the worker again (after 30 s, doubling with each such fallback of the model in a row, up to 30 min) and, once it is back with a free slot, reloads the model on its next request so it is placed again. `ollama cluster status` and the `/cluster` page mark such a model.
- Policy `auto` (default): with one worker, a model runs whole on the faster of the two machines that has room for it, else whole on the other one; only a model that fits on neither is split. Which machine is faster is measured, not assumed ([Where models go](#where-models-go)); until it has been measured a worker is used only when the model does not fit here, counting memory that unloading other models would free. Policy `spread` (or `OLLAMA_SCHED_SPREAD=1`) splits every model. Policy `worker-first` sends models from a given size to the worker first. Memory can be kept free on the first machine, and single models can have their own rule. A request can force a split or the first machine with the option `cluster_split: true|false`.
- The RPC server serves one client at a time, so one worker holds one split model. Other models load on the first machine meanwhile.

## Requirements

- Two machines running the same Ollama cluster build (the same llama.cpp RPC protocol). Their GPUs may differ: each side uses its own backend (CUDA, ROCm, Vulkan, Metal or the CPU), and the worker's devices appear to Ollama as RPC GPUs. Tested: two DGX Spark (driver 580, CUDA 13); two Apple Silicon Macs (M1 Max and M1, Metal).
- A direct link between them: a network cable with an IPv4 address on both ends in one subnet (e.g. 10.100.48.1/24 and 10.100.48.2/24), a Thunderbolt or USB4 cable between two Macs (there `add` sets the addresses itself), or any USB-C cable between two Macs (nothing to set up, the addresses are self-assigned); see [Two Macs and a USB-C cable](#two-macs-and-a-usb-c-cable). Ports with RDMA are detected automatically. The ordinary local network is used only with `--allow-lan`, alone or as the second route next to the cable; without it a worker that is reachable only over the local network is refused: the RPC server has no authentication.
- SSH from the first machine to the second (`add` copies your key with `ssh-copy-id` when only a password works).
- The worker runs in Docker when Ollama here runs in Docker and the second machine has Docker (the worker runs from the same image). Otherwise it runs natively from a copy of the build in `~/.ollama-cluster/worker`: as a systemd user service on Linux, as a LaunchAgent on macOS.

## Build the image

The official image has no RPC module, so the cluster needs its own build. On a DGX Spark with the CUDA 13 toolkit, cmake, Go and `libibverbs-dev`:

```sh
VERSION=0.40.4-cluster scripts/build_cluster_image.sh   # -> ollama-cluster:0.40.4-cluster
```

The script builds llama-server with the RPC backend and `ggml-rpc-server` (RDMA through libibverbs), the CUDA backend for compute capability 12.1, and the Ollama binary, then packs them with `Dockerfile.cluster`.

Install the command on the host (the commands run on the host, also when Ollama is in Docker):

```sh
id=$(docker create ollama-cluster:0.40.4-cluster)
docker cp "$id":/usr/bin/ollama ~/.local/bin/ollama && docker rm "$id"
```

## Attach the second machine

```sh
ollama cluster init                                   # checks only, changes nothing
ollama cluster add user@10.100.48.2 --image ollama-cluster:0.40.4-cluster
```

`add` checks both machines before changing anything, copies the image to the worker (once per version), starts the worker container (`--network host --device /dev/infiniband --ulimit memlock=-1`), and recreates the Ollama container with what the cluster needs:

- the cluster image,
- host networking on the same port (RDMA does not work through the Docker bridge),
- `/dev/infiniband` and unlimited locked memory,
- `OLLAMA_CONTEXT_LENGTH=32768` when none is set (`--context 0` leaves it unset). Without a limit large models take their full trained context: on the test machines `llama3.1:8b` with five parallel slots took 96 GB.

The container settings are saved to `~/.ollama-cluster/backups/` first, and Ollama is restarted only after confirmation (or with `--yes`). Finally a small model is loaded across both machines as a test. Running `add` again finishes an interrupted run or reports that everything is set.

The worker listens only on the addresses of its routes: the link address, and with `--allow-lan` also its address on the local network. To also drop other hosts on those networks, `add` offers a firewall rule on the worker (needs sudo there once); it admits this machine's address on every route. On Linux it is an iptables rule, or an nft rule where only nftables is installed:

```sh
sudo iptables -I INPUT ! -i lo -p tcp -m multiport --dports 50052,50053 ! -s 10.100.48.1 -j DROP
```

On a Mac worker it is a pf anchor with the same ports. `ollama cluster doctor` shows the exact command for the worker's system.

## Macs

A Mac with Apple Silicon can be the first machine, the worker, or both. There is no Docker on the Mac side: Ollama and the worker run natively, and the GPU is used through Metal.

### Build

```sh
scripts/build_cluster_darwin.sh
CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" scripts/build_cluster_darwin.sh
```

The script builds Ollama with `ggml-rpc-server` (Metal, with Apple RDMA compiled in) into `dist/ollama-cluster-darwin-arm64/` and `dist/ollama-cluster-darwin-arm64.tgz`. With `CODESIGN_IDENTITY` the binaries are signed with that Developer ID and the hardened runtime; Metal works the same.

### The link

- Thunderbolt or USB4 cable between two Macs: `ollama cluster add` sets it up, see [Two Macs and a USB-C cable](#two-macs-and-a-usb-c-cable). `networksetup -listallhardwareports` lists the ports as "Thunderbolt 1", "Thunderbolt 2", ... (`en1`, `en2`, ...) and "Thunderbolt Bridge" (`bridge0`). TCP over Thunderbolt works with the address on either; RDMA needs the address on the port `enX` itself, with the Thunderbolt Bridge inactive. Where `add` gives the cable fixed addresses, the self-assigned `169.254.x.x` address of the Thunderbolt Bridge is not used; a worker that is found by name on the cable is reached at that address.
- Any other USB-C cable between two Macs: macOS makes it a USB network link by itself, with a self-assigned `169.254.x.x` address on both ends, and Thunderbolt reports nothing for it. One Mac becomes the USB host and gets a new interface (e.g. `en19`) that `networksetup -listallhardwareports` does not list; on the other Mac one of the ports named "Ethernet Adapter (enN)" becomes active. `ifconfig -v` prints `type: USB Ethernet` for both. `ollama cluster add` uses this link as the cable, see [Two Macs and a USB-C cable](#two-macs-and-a-usb-c-cable). A Thunderbolt cable carries this USB 2.0 link too, next to its Thunderbolt one, and the worker answers by name on both: models go over Thunderbolt.
- RDMA over Thunderbolt needs macOS 26.2 or later and Thunderbolt 5 on both Macs, and `rdma_ctl enable` run once in Recovery on each. `ibv_devices` lists `rdma_enX`; `ibv_devinfo -d rdma_enX` must show `PORT_ACTIVE`. When both ends support it, the worker log shows `RDMA(Apple/UC) activated`; otherwise the connection stays on TCP. A Mac has at most 10 UC queue pairs. The "Ollama cluster" service that `add` creates sits on the Thunderbolt Bridge, so it gives TCP. For RDMA give the Thunderbolt port `enX` of each Mac a static address in one subnet yourself (System Settings > Network, or `networksetup -setmanual "Thunderbolt 1" 10.100.49.1 255.255.255.0`) and add the worker by that address; `add` then uses these addresses and creates no service.
- Ethernet or Wi-Fi works with `--allow-lan`, only slower: as the only route when there is no cable, or as the fallback next to the cable.

### Two Macs and a USB-C cable

The cable: any USB-C cable with data wires between the USB-C ports of two Apple silicon Macs. macOS makes it a network link by itself. A Thunderbolt 3, 4 or 5 or USB4 cable is faster and comes up as Thunderbolt Bridge. Any other USB-C cable comes up as a USB network link; the USB 2.0 charging cable that ships with a Mac gives 480 Mb/s.

With the cable plugged in:

```sh
ollama cluster add user@other-mac.local
```

What `add` does depends on the cable:

- Thunderbolt or USB4 cable: `add` creates a network service named "Ollama cluster" on the Thunderbolt Bridge of both Macs and gives it fixed addresses: 10.100.48.1 on this Mac and 10.100.48.2 on the other one, or the next free 10.100.x.0/24 when that subnet is taken. It needs no sudo. The system's own "Thunderbolt Bridge" service (DHCP, a self-assigned `169.254.x.x` address) stays as it is. `ollama cluster remove` deletes the service again on both Macs. The fixed address is on the interface only while a cable is connected.
- Any other USB-C cable: there is nothing to set up and no network service is created. The addresses are self-assigned (`169.254.x.x`) and change when the cable is plugged in again or when the Macs swap USB roles, so they are not taken from the configuration: this Mac finds the worker on the cable by its Bonjour name (`other-mac.local`) each time, and the worker listens on the self-assigned addresses of its wired interfaces while they exist.
- No cable: without `--allow-lan`, `add` stops and asks for the cable. With `--allow-lan` (below) both kinds of cable are prepared, and a cable plugged in later is used at the next model load.

Cable plus Wi-Fi or Ethernet:

```sh
ollama cluster add user@other-mac.local --allow-lan
```

This records both routes. Each model load takes the cable while it is plugged in and the local network while it is not. A loaded model stays on the route it started on; unload it (`ollama stop <model>`), or let it expire, to move it. The worker then listens on both addresses, so the RPC port, which has no authentication, is on the local network: use `--allow-lan` only on a network you trust, and add the firewall rule that `add` offers.

Adding without the cable: with `--allow-lan`, `add` prepares the cable too (the Thunderbolt addresses when both Macs have the port, and the search for a USB-C cable), and the cable is used from the first model load after it is plugged in. Without `--allow-lan`, `add` stops and asks for the cable.

What the cable changes for speed. Generation pays the network on every token, and the cable takes most of that away: between an M1 Max MacBook Pro and an M5 Max MacBook Pro, ping over a USB 2.0 charging cable took 0.67 ms on average (0.90 ms at most), against 26.9 ms on average (208 ms at most) over Wi-Fi, and a model on the worker generated about three times faster over the cable than over Wi-Fi ([measured](#measured-between-two-macs-over-a-usb-c-cable)). A USB 2.0 cable (480 Mb/s) is still the limit of that route: a model loads onto the worker at about 40 MB/s (4.9 GB in 2 minutes) and generates there at 25-35 tok/s at most, whatever the worker reaches alone. A Thunderbolt cable loads the same model in 13 s ([measured](#measured-between-two-macs-over-a-thunderbolt-cable)); USB 3 cables have not been measured between Macs here.

`ollama cluster doctor` shows every route of the worker:

- `cable 10.100.48.2, in use`: the cable is connected and models load over it;
- `cable 169.254.190.5 (USB-C, self-assigned address), in use`: the worker was found on the USB-C cable at this address and models load over it; `(Thunderbolt, self-assigned address)` says that the link is the Thunderbolt one of a Thunderbolt cable;
- `cable not connected, models go over the local network`: plug the cable in, the next model load takes it;
- `cable 10.100.48.2, connected, worker does not answer`: this Mac has its cable address but the worker does not answer there; models go over the local network meanwhile, and `ollama cluster add` run again sets the worker up for the cable;
- `local network 192.168.1.20, fallback`: the cable is in use and the local network is there for when it is not.

A worker with only the cable route is not used while the cable is unplugged; models then load on this Mac.

Limits of the USB-C cable with self-assigned addresses:

- It needs Bonjour: the `.local` name of the worker must resolve on the main Mac.
- Wi-Fi with a self-assigned address is never treated as a cable; only wired interfaces count.
- The firewall rule on such a worker admits the whole range 169.254.0.0/16, because the address of the main Mac on the cable is not known in advance.
- Which Mac becomes the USB host is decided when the cable is plugged in, and both ends get a self-assigned address either way. Both were run between two Macs. Only the USB host reads the speed of the link; the USB device sees what its own port carries, which is enough for `doctor` to name a USB 2.0 cable on either Mac.
- Some Thunderbolt-only active cables carry no USB data; they work only between Thunderbolt ports.

The Thunderbolt setup by hand, for those who prefer it. On this Mac:

```sh
networksetup -createnetworkservice "Ollama cluster" "Thunderbolt Bridge"
networksetup -setmanual "Ollama cluster" 10.100.48.1 255.255.255.0
networksetup -setv6off "Ollama cluster"
networksetup -getinfo "Ollama cluster"        # IP address: 10.100.48.1
```

On the other Mac the same with 10.100.48.2, then `ollama cluster add user@10.100.48.2`. To undo it on each Mac:

```sh
networksetup -removenetworkservice "Ollama cluster"
```

### The worker

On a Mac the worker is a LaunchAgent (`com.ollama.cluster-worker`, log in `~/.ollama-cluster/worker.log`). A LaunchAgent runs only while its user is logged in, so on the worker Mac turn on automatic login (System Settings > Users & Groups) and keep it awake:

```sh
sudo pmset -a sleep 0 disksleep 0
```

However the worker ends (the service being stopped, `kill`, Ctrl-C), it stops its RPC servers and the models it runs before it leaves: each child is in a process group of its own, gets SIGTERM and after 5 s SIGKILL. A worker that was killed outright cannot do that; the next one finds an RPC server of the same build still listening on its port, stops it and says so in its log. Anything else on the port is left alone and named in the error.

### A worker without SSH

`ollama cluster add` sets the worker up over SSH. A Mac that accepts no SSH (Remote Login off, a managed Mac) can still be a worker: start the worker there by hand and write it into `cluster.json` on the main Mac.

On the worker, in Terminal, from the unpacked build:

```sh
bin/ollama cluster worker --auto-cable                       # a USB-C cable only
bin/ollama cluster worker --auto-cable --addr 192.168.1.64   # and its address on the local network
```

It runs in that window until Ctrl-C and installs nothing. The [Application Firewall](#application-firewall) applies as to any worker: a build signed with a Developer ID is admitted without a question while "Automatically allow downloaded signed software" is on.

On the main Mac, `cluster.json` (see [Day to day](#day-to-day) for where it lives):

```json
{"workers": [{
  "name": "work", "host": "other-mac.local", "auto_cable": true,
  "addr": "169.254.190.5", "local_addr": "169.254.123.29", "link": "direct",
  "lan": {"addr": "192.168.1.64", "local_addr": "192.168.1.6"},
  "mode": "native", "os": "darwin", "arch": "arm64"
}]}
```

`addr` and `local_addr` are the self-assigned addresses of the cable on the worker and on this Mac as they are now (`dns-sd -G v4 other-mac.local` and `ifconfig`); the pair found at each model load replaces them. `lan` is the worker and this Mac on the local network; leave it out when the worker runs without `--addr`.

`status`, `doctor` and `policy` work as with any worker; `doctor` prints the command that starts the worker when it does not answer. `upgrade` and `remove` cannot reach it: `remove` takes it out of the configuration and says that the worker is to be stopped by hand.

### Application Firewall

The macOS Application Firewall is on by default. A locally built (ad-hoc signed) `ggml-rpc-server` that accepts connections makes macOS ask "Allow incoming connections?" on the worker's screen, and until someone clicks Allow the head hangs ("RPC hello exchange with the server failed"). Two ways out:

- sign the build with a Developer ID (`CODESIGN_IDENTITY` above): with "Automatically allow downloaded signed software" on (the default), the firewall admits it without an exception;
- or add an exception on the worker; `ollama cluster add` offers it and `ollama cluster doctor` prints it:

```sh
sudo /usr/libexec/ApplicationFirewall/socketfilterfw --add ~/.ollama-cluster/worker/lib/ollama/ggml-rpc-server --unblockapp ~/.ollama-cluster/worker/lib/ollama/ggml-rpc-server
```

### Local Network privacy

Since macOS 15, a program that opens a connection to an address on the local network needs the Local Network permission; accepting connections does not. So a Mac worker needs nothing, but on a Mac head Ollama (its llama-server connects to the worker) and the `ollama cluster` command (it asks the worker for its status) do. Without the permission the connection fails with "no route to host", and `ollama cluster status` and `doctor` say so.

Exempt are programs started from Terminal.app or over SSH (and their children), launchd daemons, root and Apple's own tools. Not exempt are LaunchAgents, apps, and programs started from third-party terminal apps. Fixes, one of:

- allow the program in System Settings > Privacy & Security > Local Network (macOS remembers it by its code signature, so an ad-hoc build asks again after each rebuild; a Developer ID build keeps the permission);
- run Ollama from Terminal.app, over SSH, or as a LaunchDaemon;
- allow the link's subnet for all programs (macOS 15.5 or later, then restart):

```sh
sudo defaults write com.apple.network.local-network AllowedEthernetLocalNetworkAddresses -array "10.100.48.0/24"
sudo defaults write com.apple.network.local-network AllowedWiFiLocalNetworkAddresses -array "10.100.48.0/24"
```

### Measured over Wi-Fi and a virtual network

Head: MacBook Pro M1 Max 64 GB. Workers: MacBook Air M1 8 GB on the same Wi-Fi, and a Linux VM (OrbStack, Ubuntu 24.04 arm64, CPU only) on the head itself. All TCP, set up with `ollama cluster add --allow-lan`, `qwen2.5:0.5b`, greedy decoding, 48 tokens through `/api/generate`:

| Placement | Generation |
|---|---:|
| one machine (M1 Max) | 72 tok/s |
| split by layers with the Air over Wi-Fi | 22 tok/s |
| tensor parallel with the Air over Wi-Fi | 0.9 tok/s |
| split by layers with the Linux VM (CPU) | 18 tok/s |

Every placement produced the same text as the single machine. The drop is the network latency paid on every token (tensor parallelism pays it on every layer); this shows that the split works between a Mac and a Mac or Linux worker, not a recommended setup. Use a direct cable, and RDMA where both ends have it.

The switch between routes was checked with the Linux worker on two addresses, the first one standing in for the cable: with both up the model loads over the first; after the first address is taken away the next load goes over the second, and back again once it returns. A model that was loaded over the address that went away is given up by the worker after about 8 seconds, which frees its memory there. Every load produced the same text.

The USB-C cable route was run end to end on Linux, with the main Ollama and the worker in two network namespaces joined by a link with self-assigned addresses and the name of the worker in `/etc/hosts`: the worker is found by name and the model splits over the link; after both ends get other addresses under a loaded model, the runner is stopped and the next request loads the model over the new addresses; with the link down the model loads on the main machine, and with the local network as the second route it loads over that; with the link up again the next load is back on it, without any command. Every load produced the same text as one machine. Between two Macs the cable was run plugged in (next section; 140 requests in a row over 7 minutes without an error), and `add --allow-lan`, `doctor` and `remove` with the cable unplugged. Unplugging the cable under a loaded model has not been run between two Macs yet.

### Measured between two Macs over a USB-C cable

Head: MacBook Pro M1 Max 64 GB, busy with other work during the run (load average 8 and above, another model server on its GPU, 3-6 GiB of memory free). Worker: MacBook Pro M5 Max 64 GB with about 21 GiB free. Cable: the USB 2.0 charging cable, the head as USB host. Greedy decoding, 256 tokens, `num_ctx` 4096, three requests per row through `/api/generate`:

| Model | Placement | Route | Load | Generation |
|---|---|---|---:|---:|
| llama3.1:8b | one machine (the busy M1 Max) | | 3 s | 15.5-16.5 tok/s |
| llama3.1:8b | whole model on the worker | USB-C cable | 128 s | 25.8-28.7 tok/s |
| llama3.1:8b | split by layers | USB-C cable | 63 s | 20.4-28.0 tok/s |
| llama3.1:8b | tensor parallel | USB-C cable | 75 s | 2.7 tok/s |
| qwen2.5:0.5b | one machine (the busy M1 Max) | | 2 s | 63-75 tok/s |
| qwen2.5:0.5b | whole model on the worker | USB-C cable | 11 s | 32-37 tok/s |
| qwen2.5:0.5b | split by layers | USB-C cable | 4 s | 55-73 tok/s |
| qwen2.5:0.5b | tensor parallel | USB-C cable | 10 s | 2.7-3.2 tok/s |
| qwen2.5:0.5b | whole model on the worker | Wi-Fi | 13 s | 10.9-12.9 tok/s |
| qwen2.5:0.5b | split by layers | Wi-Fi | 7 s | 13.3-17.3 tok/s |
| qwen2.5:0.5b | tensor parallel | Wi-Fi | 15 s | 1.0 tok/s |

What the rows say:

- The cable route works between two Macs as it is: the head found the worker by its name on the self-assigned addresses, and `doctor` showed `cable 169.254.190.5 (USB-C, self-assigned address), in use`.
- With the model on the worker, the cable generates about three times faster than Wi-Fi (32-37 against 11-13 tok/s).
- The USB 2.0 cable is the limit of a model that lives on the worker: 25-35 tok/s for a small and for a medium model alike, and 38 MB/s while loading.
- A busy head gains from the worker even over this cable: llama3.1:8b ran at 26-29 tok/s on the worker against 16 on the head, and took no memory of the head. Earlier in the same session the head had 3.4 GiB free and could not load the model at all.
- Tensor parallelism is not for these links: 2.7-3.2 tok/s over the cable and 1.0 over Wi-Fi (see [Tensor parallelism](#tensor-parallelism)).
- llama3.1:8b produced the same text in every row. qwen2.5:0.5b produced the text of one machine in the rows split by layers and in the first request with the model on the worker; the later requests on the worker and tensor parallel produced another text. The cause was not looked into.

The worker of this run was started by hand, because the Mac accepts no SSH: see [A worker without SSH](#a-worker-without-ssh).

### Measured between two Macs over a Thunderbolt cable

The same two Macs, a Thunderbolt cable between them (link 40 Gb/s: the M1 Max has Thunderbolt 4), self-assigned addresses on the Thunderbolt Bridge of both. The head was busier than in the run above (load average 25-37, other model servers on its GPU). Ping from the head: 0.50 ms on average over Thunderbolt, 1.0-1.5 ms over the USB 2.0 pair of the same cable, 15-39 ms over Wi-Fi. Greedy decoding, 256 tokens, `num_ctx` 4096, through `/api/generate`:

| Model | Placement | Route | Load | Generation |
|---|---|---|---:|---:|
| llama3.1:8b | runner of its own on the worker | Thunderbolt | 7 s the first time | 91.8-92.2 tok/s |
| llama3.1:8b | runner of its own, 4 slots, 4-16 requests at once | Thunderbolt | | 237-256 tok/s in total |
| llama3.1:8b | runner of its own, 8 slots (`OLLAMA_NUM_PARALLEL=8`), 8-16 requests at once | Thunderbolt | | 451-455 tok/s in total |
| llama3.1:8b | runner of its own, 16 slots, 16-32 requests at once | Thunderbolt | | 530-568 tok/s in total |
| llama3.1:8b | the head alone (rule `here`), one request | | 1 s | 30-31 tok/s |
| llama3.1:8b | the head alone, 4 / 8 / 16 slots, all filled | | | 66 / 131 / 186 tok/s in total |
| qwen2.5:0.5b | runner of its own on the worker | Thunderbolt | 4 s the first time | 408-417 tok/s |
| llama3.1:8b | whole model on the worker, RPC | Thunderbolt | 13 s | 31.6-51.9 tok/s |
| llama3.1:8b | split by layers | Thunderbolt | 3 s | 15.6-23.3 tok/s |
| llama3.1:8b | tensor parallel | Thunderbolt | 17 s | 1.4-1.9 tok/s |
| qwen2.5:0.5b | whole model on the worker, RPC | Thunderbolt | 2 s | 30.3-44.9 tok/s |
| llama3.1:8b | whole model on the worker, RPC | USB 2.0 pair of the cable | 110 s | 23.0-29.8 tok/s |
| llama3.1:8b | the same with `LLAMA_ARG_BACKEND_SAMPLING=1` | USB 2.0 pair of the cable | 117 s | 29.3-46.8 tok/s |
| llama3.1:8b | the same with `LLAMA_ARG_BACKEND_SAMPLING=1` | Thunderbolt | 3 s | 35.3-36.7 tok/s |

On one Mac, with the worker on 127.0.0.1 of the M1 Max (what the RPC path costs with no link at all):

| Model | Placement | Load | Generation |
|---|---|---:|---:|
| qwen2.5:0.5b | runner of its own on the worker | 0.5 s | 142-208 tok/s |
| qwen2.5:0.5b | whole model on the worker, RPC (`OLLAMA_CLUSTER_NATIVE=0`) | 1 s | 76-77 tok/s |
| qwen2.5:0.5b | runner of its own, 4 requests at once (`OLLAMA_NUM_PARALLEL=4`) | | 548 tok/s in total |
| llama3.1:8b | runner of its own on the worker | 15 s the first time | 36.0-36.5 tok/s |
| llama3.1:8b | llama-server started by hand, no cluster | | 30.9-35.8 tok/s |

One machine against both, 16 slots per machine (`OLLAMA_NUM_PARALLEL=16`), 256 tokens per request, tokens per second in total. The GPU of the head was held by another program all night (load average 60 to 440), so this is a very unequal pair: the head generated 3 to 8 times slower than the worker, and its speed with this model, measured at every load, moved between 24 and 173 tok/s.

| Model | Requests at once | Worker alone | Head alone | `both` |
|---|---:|---:|---:|---:|
| qwen2.5:0.5b | 1 | 366-368 | 122-148 | 367-377 |
| qwen2.5:0.5b | 16 | 2488-2504 | 651-778 | 2488-2524 |
| qwen2.5:0.5b | 32 (three passes) | 2531-2569 | 669-713 | 2562-2591 |
| qwen2.5:0.5b | 48 | | | 2278-2582 |
| qwen2.5:0.5b | 96 | 2648 | 482-901 | 2576-3144 |
| qwen2.5:0.5b | 480 | 2438-2519 | | 2640-2903 |
| llama3.1:8b | 16-32 | 530-568 | 186 | 563 (placed on the worker: no room on the head) |
| llama3.1:8b | 64-96 | 444-507 | | |
| Qwen3.5-4B Q4_K_M (`hf.co/unsloth/Qwen3.5-4B-GGUF`) | 1 | 103-125 | 36-39 | 113-124 |
| Qwen3.5-4B Q4_K_M | 16-96 | 450-528 | 175-176 | 527-548 (placed on the worker) |

- With 480 requests queued `both` did 2640-2903 tok/s against 2438-2519 on the worker alone (7 to 18 % more), and a request took 17-21 s on average instead of 23-25 s (the slowest 35-40 s instead of 45-49 s). The head alone did 482 tok/s that night. No request failed in any run.
- With up to 96 requests `both` did what the worker does alone, within the spread between runs. That is the rule working: a request on the slower machine would end after the faster one has finished everything else.
- A request handed to the slower machine on a wrong estimate used to cost the whole batch: in one of six passes of 32 requests the head had measured itself at 158 tok/s, got two requests, ran them at 61 tok/s, and the batch took 4.6 s instead of 3.2 s. Since a request can be started again on the other machine ([The same model on both machines](#the-same-model-on-both-machines)), the three passes of 32 took 3.2 s each, as on the worker alone.
- Conversations instead of single requests: 64 chats at once, each with a first message of 2500 tokens, three turns, 100 tokens per answer, not streamed, the model loaded with their context size before the start. Worker alone 13.5-13.9 s (slowest request 7.2-7.9 s); `both` 13.1 s (7.0 s). Before the hand-out counted prompts, `both` took 15.2 s and its slowest request 12.2 s, with 31 s of prompt processing in total instead of 13 s: long prompts had gone to the slower machine. The same conversations a second time, their prompts in the cache: 8.3-8.6 s on the worker alone, 8.3 s with `both`.
- A first request with another `num_ctx` reloads the model, which takes about 9 s with `both` (unload on both machines, load, measuring both) and under 2 s on the worker alone. Clients that change the context size between requests pay that every time.
- An earlier worker build failed 1-7 % of the requests of a long queue (`runner: EOF`), which made the worker alone look slower than it is; the rows above are from the build without that defect.
- llama3.1:8b and Qwen3.5-4B with 16 slots did not fit on the head that night, so the rule `both` placed them on the worker alone; their `both` rows show that fallback. These models were not measured on both machines with the final hand-out.
- Qwen3.5-4B is a vision model: its projector (0.67 GB) went to the worker as a second file, and a question about a picture was answered there.

What the rows say:

- The Thunderbolt cable loads a model ten times faster than the USB 2.0 one (4.9 GB in 13 s against 128 s). Generation through RPC gains much less: the cable was not what held it back.
- Through RPC every token costs a round trip to the main machine and the full table of token probabilities coming back (0.5 MB per token for llama3.1:8b, 0.6 MB for qwen2.5:0.5b, counted on the wire). `--backend-sampling` of llama-server leaves the choice of the token on the worker: over USB 2.0 that gave 29-47 tok/s against 23-30, over Thunderbolt nothing.
- A runner of its own on the worker has none of these costs: llama3.1:8b ran at 92 tok/s on the M5 Max against 32-52 through RPC over the same cable, qwen2.5:0.5b at 408-417 against 30-45; on one Mac it was 2-3 times faster than RPC to the same Mac, and as fast as a llama-server started by hand. The file of the model is sent the first time only (4.9 GB in 7 s over Thunderbolt).
- Tensor parallelism is slower over Thunderbolt than it was over USB 2.0 with a less busy head: its cost is the waiting, not the bandwidth.

## Mixed pairs and other Linux machines

The worker must run the same build as the head, built for its own OS and architecture. When both machines have the same OS and architecture, `add` copies this machine's build (or the cluster image). Otherwise build the worker's package and pass it with `--package` (a directory or a `.tgz` with `bin/ollama` and `lib/ollama`):

```sh
scripts/build_cluster_linux.sh                     # -> dist/ollama-cluster-linux-<arch>.tgz
ollama cluster add user@10.100.48.2 --package dist/ollama-cluster-linux-arm64.tgz
```

On a Mac head with a Linux worker, Docker is not involved: the worker runs as a systemd user service. On a Linux head with a Mac worker, the worker is a LaunchAgent ([Macs](#macs)).

Linux backends: CUDA (NVIDIA, `nvidia-smi`), ROCm (AMD, `amd-smi` or `rocm-smi`), Vulkan (any GPU with a Vulkan driver) or the CPU only. RDMA is used on Linux when the link has an RDMA port (`/dev/infiniband`, ConnectX and similar). The worker's firewall rule uses iptables, or nft where only nftables is installed; with neither, `doctor` warns and the ports stay open on the link.

## Day to day

| Command | What it does |
|---|---|
| `ollama cluster status` | machines, free memory, worker state, where loaded models sit, locations |
| `ollama cluster ls [filter] [--files]` | every model with parameters, quantization, trained context, capabilities, whether it fits this machine or needs the worker (estimate), and where its files are: the Ollama store or a repository copy |
| `ollama cluster ps` | loaded models with memory per machine, context in use, parallel slots, active requests and when they unload; free memory and state of each machine |
| `ollama cluster policy` | shows or sets where models go: `policy set auto\|spread\|worker-first [--from GB] [--keep-free-here GB]`, `policy tensor on\|off`, `policy model <name> here\|split\|worker\|tensor\|both\|auto` |
| `ollama cluster doctor [--fix]` | checks the container, locations, model links, worker, transport, firewall and the fallbacks of the last 24 h; `--fix` relinks models to the best copy |
| `ollama cluster mv <model>... <location\|store>` | moves the files of rarely used models to another location and leaves links, so they free the fast disk and keep working; `store` brings them back ([Move models to another disk](#move-models-to-another-disk)) |
| `ollama cluster bench <model>` | load time and the two llama-bench tests, pp512 (prompt processing) and tg128 (generation), on this machine alone, split, on the worker first and with tensor parallelism, cold and warm (warm: mean ± standard deviation of 3 runs); a model that cannot fit here alone is not tried here. `--only here,worker` compares the two machines and saves the result for the policy `auto` ([Where models go](#where-models-go)) |
| `ollama cluster llama -- <llama-server arguments>` | stands in for llama.cpp's server for a program that starts the server itself: the server runs on the faster machine, or with `--where both` (experimental) on both at once, and answers on the local port ([Programs that start llama-server themselves](#programs-that-start-llama-server-themselves)) |
| `ollama cluster upgrade [--image ...]` | after an update: recreates Ollama when its image tag points to a newer build and brings the workers to the same image; other settings (also the context limit) stay as they are |
| `ollama cluster remove` | removes the worker, takes it out of the configuration and recreates the Ollama container exactly as it was before `add` |

`ollama ls` and `ollama ps` stay as they are, so they keep working against an official server; `ollama cluster ls` and `ollama cluster ps` add the cluster view. Both take `--json`.

`ollama cl` is short for `ollama cluster`, e.g. `ollama cl ps`.

Every command explains what it does and changes, with examples: `ollama cluster <command> help`, `ollama cluster help <command>` or `--help`.

The configuration lives in `cluster.json` next to the models (`OLLAMA_MODELS`, or `OLLAMA_CLUSTER_CONFIG`). The fields of a worker that describe its routes:

| Field | Meaning |
|---|---|
| `addr`, `local_addr` | the main route: the worker's address and this machine's address on the same network |
| `link` | what the main route is: `rdma` (a cable with RDMA), `direct` (a cable, TCP) or `lan` (the local network) |
| `lan` | the local network as a second route next to a cable, as `{"addr": ..., "local_addr": ...}`; present only after `add --allow-lan` |
| `cable_service` | `true` when `add` created the "Ollama cluster" network service on the worker, so `remove` deletes it; the same field at the top level says so for this machine |
| `auto_cable`, `host` | set by `add` between two Macs: `auto_cable` says that a USB-C cable with self-assigned addresses is looked for at every model load, `host` is the Bonjour name of the worker (e.g. `air.local`) it is found by. A self-assigned `addr`/`local_addr` is then only the pair `add` saw; the pair found now replaces it |

The worker process gets one `--addr` per route, best first: `ollama cluster worker --addr 10.100.48.2 --addr 192.168.1.20 --port 50052 --status-port 50053`. With `--auto-cable` it also serves on the self-assigned addresses of its wired interfaces while they exist; self-assigned addresses are then not passed as `--addr`, and `--addr` may be absent. `add` writes this command into the container, the systemd unit or the LaunchAgent, and `upgrade` writes it again.

## Where models go

`ollama cluster policy` shows the policy; Ollama reads it at every model load, so a change applies to the next load without a restart.

| Setting | Effect |
|---|---|
| `policy set auto` (default) | a model runs whole on the faster machine that has room, else whole on the other one; one that fits on neither is split, the faster machine filled first (below) |
| `policy set spread` | every model is split across all machines |
| `policy set worker-first --from 30` | models of 30 GB and more go to the worker: the whole model when it fits there (nothing of it here), otherwise split with the worker filled first; smaller models stay here |
| `policy set <any> --keep-free-here 40` | 40 GB of this machine stay free for other software: a model that does not fit in the rest is split, and the split leaves those 40 GB free |
| `policy tensor on` | every model without a rule of its own runs with tensor parallelism across both machines (see below); `off` goes back to the policy |
| `policy model <name> here\|split\|worker\|tensor\|both` | a rule for one model that wins over the policy and over `policy tensor`; `auto` removes it |

### The faster machine first

Two machines are rarely equal, and the one Ollama runs on is not always the faster one. A model that only fits here by habit then answers at the speed of the slower machine, and a model that does not fit here is split by layers, which is slower than either machine alone. So under `auto`, with one worker that runs models itself, the placement of a model without a rule is, in this order:

1. the whole model on the faster machine, in memory that is free there now;
2. the whole model on the other machine, in memory free there now, so a loaded model is not unloaded while one machine has room;
3. the whole model on this machine after unloading idle models here;
4. split across both, the faster machine filled first.

The worker counts as the faster machine when it generates at least 1.15 times as fast. The two machines are compared with `ollama cluster bench <model> --only here,worker`: the model is measured warm on this machine alone and whole on the worker, and the rates are saved in `speeds.json` next to `cluster.json`. `ollama cluster add` runs this by itself at the end with the smallest local GGUF model of at most 2.5 GB (`--no-bench` skips it), and every load of a model with the rule `both` records the speeds of its two sides. The median over the models compared in the last 30 days counts. `ollama cluster status` shows `speed: 7.7x this machine (qwen2.5:0.5b: 415 against 54 tok/s, just now)` per worker, and `ollama cluster doctor` warns while the machines were never compared. Until then `auto` keeps models here as before, with one difference: a model that cannot fit here but fits on the worker goes there whole instead of being split.

The first load of a model on the worker sends its file there (4.9 GB: 7 s over Thunderbolt, about 2 min over a USB 2.0 cable, about 10 min over Wi-Fi). `auto` therefore sends a model to a faster worker only when the route to it is a direct cable or the worker already has the file; otherwise the model stays here and the log says how to send it (`ollama cluster policy model <name> worker`). The log line of every placement names its reason, e.g. `placing model on the cluster worker ... reason="the worker generates 7.7 times as fast as this machine"`.

Measured between an M1 Max (this machine, its GPU busy with another program that night) and an M5 Max (worker) over a Thunderbolt cable, models without a rule, one request, 256 tokens:

| Model | Never compared (runs here) | After the comparison (runs on the worker) |
|---|---:|---:|
| qwen2.5:0.5b | 88-98 tok/s | 408-409 tok/s |
| Qwen3.5-4B Q4_K_M | 20-21 tok/s | 119-120 tok/s |
| llama3.1:8b | 30-31 tok/s (measured with the rule `here`) | 90 tok/s |

The comparison itself took 19 s. The three models were loaded on the worker at once and took 9 GB of the 22 GB free there; this machine stayed free for the next model.

The second step of the order was checked the same night with a comparison written by hand, so that this machine counted as the faster one while it had 5 GiB free: qwen2.5:0.5b and Qwen3.5-4B stayed here, and llama3.1:8b (6.6 GiB) had no room here and went whole to the worker (`reason="this machine has no room without unloading another model"`, 94 tok/s) instead of unloading the other two. Three models then answered from the two machines.

How it reaches llama-server: a model placed only on the worker runs there on a llama-server of its own (next section); when the worker's build cannot do that, it starts here with `--device RPC0[...]`. For a split model, memory kept free here is passed as a per-device `--fit-target`. llama-server lists worker devices first and fits layers from the last device, so this machine is filled up to its target and the worker takes the rest. The worker serves several models at once (see [Several models on the worker](#several-models-on-the-worker)); when all its RPC slots hold a model, a model that would be split with it loads here as under `auto`. `ollama cluster ps` and the `/cluster` page show `worker (native)` for a model the worker runs itself and `worker` for one that runs here with all its layers on the worker.

### A model that runs on the worker itself

A model that goes to one worker as a whole (the rule `worker` or the policy `worker-first`, and the model fits in the worker's free memory) is not offloaded through RPC. The worker starts `llama-server` for it, and this machine sends every request to that server through the worker's status port. Only the text of the request and of the answer crosses the link, so the model runs at the speed of the worker alone, over a cable and over Wi-Fi alike. Over RPC the same placement pays for every token: this machine builds the graph, waits for the worker and fetches the result ([measured](#measured-between-two-macs-over-a-thunderbolt-cable)).

- **The model file** is sent once: `PUT /v1/blobs/sha256-...` on the status port, resumable and checked against its digest, into the worker's cache (`~/Library/Caches/ollama-cluster/blobs` on a Mac, `~/.cache/ollama-cluster/blobs` on Linux; `ollama cluster worker --blob-dir <dir>`). The next load starts from the worker's disk. Before a file is accepted the worker keeps 10 GiB of its disk free (`--blob-keep-free <bytes>`): it removes the least recently used files that no runner uses, and refuses the file when that is not enough. A projector, a draft model and adapters travel the same way.
- **The route** is chosen at every request, the cable first. Unplug the cable and the next request goes over the local network to the same loaded model; nothing is loaded again. A request that was running when the link went away fails, as it does when a local llama-server dies.
- **The lease.** The main Ollama renews a lease on the runner every 5 s. The worker stops a runner whose lease ran out (the main machine is off, or it had no route for 20 s) and so frees its memory. Unloading the model stops the runner at once. A request that is being answered keeps the lease alive only while data moves. Runners that a killed worker left behind are stopped when the worker starts again.
- **What the worker accepts.** The status port is as open as the RPC port: whoever reaches it can start a runner. What such a peer cannot do: name a file on the worker (model files go by their SHA-256 into the cache, an upload states its length, uploads together never eat into the free margin, a half-sent file nobody continues is removed after an hour); pass an option that names a file or an address (only the llama-server options of a fixed list pass: context, slots, cache types, batch sizes, templates, speculative decoding); reach the runner from outside (it listens on 127.0.0.1) or make it fetch a URL (llama-server runs `--offline` and, with patch 005, refuses remote media too); keep a runner without renewing (a lease is 5 minutes at most); start more than 4 runners (`--max-runners`); learn the id that stops or drives another machine's runner from the status (only its short form is published); or come in from a web page (requests whose `Host` is not an IP address are refused).
- **Where it shows.** `ollama cluster ps` prints `worker (native): <name> <size>`. `ollama cluster status` has a section "Runners on workers" with the model, its state and the lease. `ollama cluster doctor` has a row `Runner`: `native, model cache <size> in <dir>`, or a warning for a worker whose build has no runner. Such a worker gets its models through RPC as before.
- `OLLAMA_CLUSTER_NATIVE=0` in the environment of the main Ollama turns it off: models placed on the worker go through RPC.

A model that does not fit on the worker is split as before, the worker filled first.

### Programs that start llama-server themselves

Not every model runs through Ollama. Tools that evaluate or edit models start llama.cpp's server themselves, with their own file and their own adapters, and keep it for hours. For them the worker is reachable through a stand-in:

```
ollama cluster llama -- --model model.gguf --lora a.gguf --lora b.gguf --port 8080 -c 8192 -np 8
ollama cluster llama --install ~/bin/cluster-llama     # a script for programs that take the path of the server binary
```

It takes the arguments of llama-server after `--`. With one usable worker that runs models itself, counts as faster ([The faster machine first](#the-faster-machine-first)) and has memory for the files, it sends the model and its `--lora` adapters to the worker once (by digest; the adapters eight at a time), starts the server there and answers on `--host:--port` as a local server would: `/health` says `Loading model` until the server is ready, then every request goes through unchanged, streamed ones as they come, errors with their status and body. The server's log is copied to stdout. Otherwise, and when the worker fails to load the model, llama-server runs on this machine with the arguments exactly as given, in the same process (`--local <path>` or `OLLAMA_CLUSTER_LOCAL_LLAMA` name another binary than the one shipped with Ollama). One line on stderr says where it runs and why: `running on the cluster worker work: it generates 7.7 times as fast as this machine`, `running here: worker work was never compared with this machine ('ollama cluster bench')`. `--where worker` runs it on the worker whatever the comparison says and fails instead of running here; `--where here` never uses the worker (`OLLAMA_CLUSTER_WHERE`).

What it does for the caller:

- Arguments about the machine that runs the model (`-ngl`, `-t`, `-tb`, `--mlock`, `--device`) are left to the worker. `--slot-save-path` becomes a private directory on the worker, so `POST /slots/<n>?action=erase|save|restore` works; file names with a path are refused by llama-server itself. An argument the worker does not take keeps the server here.
- `GET /lora-adapters` lists the adapters with the paths the caller passed, in its order, not with their names in the worker's cache; `/v1/models` names the model as the caller did.
- SIGTERM stops the server on the worker and exits 0. A stand-in that is killed frees the worker by itself within 20 s.
- The digest of a file is remembered by path, size and modification time, so a 28 GB model is read once.

The worker's llama-server is the llama.cpp build of this package, not the caller's own, so numbers that depend on the exact build (top log-probabilities, greedy ties) can differ from a run on the caller's binary: keep one run on one of them.

Measured with a worker on an M5 Max and the caller on an M1 Max (Thunderbolt): llama3.1:8b started through the stand-in was ready in 3 s (the file was already on the worker) and generated at 92.8 tok/s for one request and 264 tok/s for four at once, where the same model on the M1 Max gave 30; after SIGTERM the worker's memory was free at once, after SIGKILL within 28 s.

A real run of such a tool, the same one twice: an evaluation of a 1.2B model with one adapter (140 answers of up to 600 tokens, 4 at once), once with its server on the M1 Max and once, a day later, through the stand-in on the M5 Max while the M1 Max was busy with other work. By the tool's own journal, the answers without the adapter took 261 s in all on the M1 Max and 109 s through the stand-in (97 against 233 tok/s per stream), those with the adapter 607 s and 165 s (55 against 205 tok/s), for the same number of tokens within 1 %. One answer of 140 came out differently, which is the difference between two llama.cpp builds named above. With 32 requests at once the same tool got 1631-1687 tok/s in total from the M5 Max through the stand-in (600 answers, the model file already there).

#### Both machines at once

> **Experimental.** Its tests use simulated servers. It has not been shown yet that it is faster between two real machines; two earlier versions were slower than the faster machine alone. Without `--where both` nothing of this section applies.

`--where both` (or `OLLAMA_CLUSTER_WHERE=both`; `--install <path> --where both` writes a script that passes it) runs the caller's server twice with the same arguments: on the worker as above, and on this machine with the llama-server of this package on a private port. The stand-in answers on the caller's address and hands out the requests:

- Before `/health` says ok, the stand-in measures both machines at the same time with 1, 2, 4, ... short requests at once up to the `-np` slots and prints one line per machine, e.g. `this machine generates A / B / C tok/s in total with 1 / 2 / 4 requests at once`. These lines only inform and name the faster machine; a machine whose measurement fails is handled like one whose server did not start.
- Generation requests (`/completion`, `/v1/chat/completions`, `/infill`, embeddings and the like) start on the faster machine alone. The stand-in then tries giving the other machine a quarter of the slots, comparing the total of the caller's real answers over windows of 10 to 30 s in turn with and without it, and keeps it only when the total is clearly higher; it goes on trying more, and from time to time less, so a machine that gets busy is dropped again. One line on stderr says each change. Windows in which the caller keeps fewer than three quarters of the slots busy do not count, so this needs a caller that sends clearly more requests at once than the faster machine can use; one that works in short batches stays on the faster machine. When all `-np` slots of both are busy, a request waits in the stand-in for its turn.
- Adapter scales (`POST /lora-adapters`) and erasing a slot go to both, so either can take the next request; the caller gets the worker's answer, or the answer of the machine that failed. Saving and restoring a slot answer 501: a slot file lives on one machine. Everything else is answered by the worker.
- `/health` says `Loading model` until both are up. A server here that does not load (this machine has no memory left) leaves the worker to serve alone; a worker that does not load is handled as without `both`. A machine whose server ends while serving is left out, and a request it had not answered yet goes to the other one. Both logs go to stdout, the lines of this machine marked `here: `. SIGTERM ends both; a stand-in that is killed outright leaves no server here either, since a watcher next to that server ends it within about two seconds.

Both machines must run the same llama.cpp build (the worker's status says which). With another build, with `--local`, without a usable worker or on Windows, one line on stderr says why, and the choice is made as with `--where auto`.

It helps only a caller that sends more requests at once than the faster machine can use: with a few at once the faster machine is best alone and gets them all. How many that is depends on the model and on the answers: with a 1.2B model and long answers an M5 Max did 1104 tok/s in total with 16 at once and 1645 with 32, so a caller with 8 or with 32 at once gains nothing from a second machine.

### The same model on both machines

> **Experimental.** Measured on one pair of Macs. It is off unless you turn it on for a model.

The rule `both` (`ollama cluster policy model <name> both`, or `"cluster_both": true` in the options of a request) loads the whole model twice: on this machine and, as a runner of its own, on the worker. Each side has the slots of `OLLAMA_NUM_PARALLEL`, so twice as many requests run at once.

Requests wait in one queue and are handed out only when a machine has a free slot. A request goes where it is expected to finish first, and the estimate has two parts:

- Its prompt. Each machine remembers the prompts of the requests it answered last. A request whose prompt continues one of them (the next turn of a conversation) has almost nothing to process there and everything on the other machine, so a conversation with a long context stays where it is and one with a short context moves to the faster machine. llama-server processes the prompts of its slots one after another, so the prompts a machine has not finished yet are counted ahead of a new one: sixteen long prompts are not handed to one machine as if each were alone.
- Its answer, at the speed a stream has on that machine with the streams already running there.

The machine with the better estimate takes the next request in line. What the other one takes depends on whether the requests keep coming. As long as they do not, it takes the last request in line only when that request finishes there sooner than it would after waiting its turn: a batch that ends is over sooner when the faster machine does it alone in a few rounds. When on average more requests are in the system than the faster machine has slots, for longer than two of its rounds (agents that ask again as soon as they are answered), the other machine takes the last request in line as soon as it has a free slot. That request is slower, but every request behind it moves up, and both machines are full. A request moves unless reading its prompt again on the other machine would take longer than writing its answer there: a system prompt shared by all requests never keeps one back, while the next turn of a long conversation stays with its context on the faster machine and is judged as before. When the average falls below the faster machine's slots again, the first way applies. The log says `model on both machines: more requests keep coming than the faster machine has slots ...` when this starts and `... demand has fallen ...` when it ends.

Both speeds of each machine, prompt processing and generation, are measured with one request of about 300 prompt tokens before the model answers its first request, and are kept up to date from the requests it finishes; the log says `model on both machines: <side> generates at <n> tok/s`, `... processes prompts at <n> tok/s` and later `<m> tok/s per stream with all <N> slots busy`.

A request given to the slower machine is not lost to it. While nothing of it has been passed to the client, the other machine may start it again when it has a free slot: when the first run has produced output and, at its pace, will need longer than the whole request takes on the other machine, or when it has produced nothing in the time the other machine needs for all of it. The first run that has something to pass on answers, and the other one is cancelled. A request that is not streamed (`"stream": false`, also through the OpenAI-compatible endpoints) can be started again until it is complete; a streamed one until its first token. A request that has waited longer goes first: a second run of an older request takes a free slot before a younger request that waits, and gives way to an older one. While requests keep coming (see above) waiting requests always come first, and a slot goes to a second run only after it has stayed free for twice the usual time a caller takes to ask again (at least a quarter of a second, at most 5 s), each slot counted from its own moment and a slot never used open at once; a second run that gave its slot to a waiting request can be started again later: in a flow the callers take the free slots first, and when the requests stop, the requests still running on the slower machine are started again on the faster one. This bounds what a wrong estimate, or a machine that slows down under other work, can cost: about the time of one request on the faster machine. The log notes the first time it happened after a load (`a request started on this machine was finished sooner by cluster worker`); with `OLLAMA_DEBUG=1` every hand-out and every second run is logged with the estimates it compared.

What it gives depends on how the requests come ([measured](#measured-between-two-macs-over-a-thunderbolt-cable)). One request, or a batch that ends within about as many as the faster machine has slots, runs on the faster machine alone. Requests that keep coming, more of them at a time than the faster machine has slots, get the capacity of the slower machine on top. It is for agents that ask in parallel all the time, a large batch, one job cut into many parts. One request alone runs on the faster machine and is not faster for the second one. No way was found to make one request faster with two machines over a link without RDMA: split by layers, the machines take turns; tensor parallelism waits for the link twice per layer; a draft model on the second machine loses to the same draft next to the model. More slots on one machine give more than the second machine does: llama3.1:8b on an M5 Max went from 250 tok/s in total with 4 slots to 540 with 16.

Measured with the model files already on both machines (llama3.2:1b, 16 slots per machine, answers of 256 tokens, 32 callers that ask again the moment they are answered; the worker an M5 Max, this machine an M1 Max whose GPU another job was using):

| Where it runs | tok/s in total |
|---|---:|
| the worker alone | 1575-1621 |
| this machine alone | 449 |
| both, 32 callers | 1798-2012 |
| both, 96 callers | 2014 |

That is 88 to 98 % of the sum, and 11 to 28 % more than the faster machine alone; what the second machine adds is what it does alone, here a quarter. With 32 slots instead of 16 the worker alone did less with this model (1477-1560), so 16 slots was each machine at its best. Callers that need time to ask again cost a part of it: with about 0.35 s between an answer and the next request, both gave 1672-1837 against 1655-1776 on the worker alone, since a slot of the faster machine then stands free until its caller is back while the slower machine holds the requests that would have waited for it.

It applies with one worker, when the model fits here and fits in the worker's free memory. A model that does not fit here goes to the worker alone when it fits there, one that fits only here stays here, and otherwise it is placed as without the rule. When the worker side fails to start or goes away, the model keeps answering from this machine (a request that failed on the worker before it answered anything is sent here) and the worker side is started again in the background (after 30 s, then at doubling intervals up to 5 min). Embedding models are not doubled. `ollama cluster ps` prints `both: here <size> + <name> <size>`.

### Tensor parallelism

Split by layers, the two machines compute one after the other, so a split model is slower than the same model on one machine. With tensor parallelism (llama.cpp `-sm tensor` over RPC, from llama.cpp b11521) both machines compute every layer, each with half of the weights, and exchange partial results directly; over a link with RDMA generation gets faster than on one machine, also for models that fit here. Turn it on for all models with `ollama cluster policy tensor on`, or for one model with `ollama cluster policy model <name> tensor`; a request can force or forbid it with `"cluster_tensor": true` or `false` in its options.

It needs RDMA. The machines exchange partial results twice per layer and token (65 times per token for llama3.1:8b), and over TCP each exchange waits for the network. Between two Macs llama3.1:8b generated 2.7 tok/s over a USB 2.0 cable and 1.4-1.9 tok/s over a Thunderbolt cable with a busy main Mac, against 26-52 with the whole model on the worker through RPC; qwen2.5:0.5b generated 1.0 tok/s over Wi-Fi ([USB-C](#measured-between-two-macs-over-a-usb-c-cable), [Thunderbolt](#measured-between-two-macs-over-a-thunderbolt-cable)). The arithmetic leaves no room without RDMA: an M5 Max computes a token of an 8B model in about 10 ms, the second Mac could save 4 ms of that at best, and 65 exchanges over Thunderbolt (0.25-0.5 ms each) cost 16-32 ms. With the model at 70B the second Mac could save about 30 ms per token and 161 exchanges cost 40-80 ms. RDMA brings an exchange under 0.05 ms, and it needs Thunderbolt 5 on both Macs. This build also sends the compute graph again with every token in this mode (4.4 MB per machine and token for a 0.5B model, measured on one Mac), which a USB 2.0 cable alone turns into 5 tok/s at most. `ollama cluster doctor` warns when tensor parallelism is on and the link to the worker has no RDMA.

How it runs: llama.cpp pairs exactly two RPC servers, so the GPU of this machine is served by a second RPC server that Ollama starts next to llama-server and stops with it. It listens on the address of this machine on the route the model loads over (`local_addr` of the worker, or of its `lan` route while the cable is unplugged): through 127.0.0.1 the connection stays on TCP and generation was 4x slower than on one machine (llama3.1:8b 13 tok/s). llama-server gets `--rpc <worker>,<this machine> --device RPC0,RPC1 --split-mode tensor --tensor-split 1,1 -ngl 999 --fit off`. The worker comes first: the first server listens for the second one on its RPC port + 1000 (51052 for the first slot of the worker, 51054 and 51055 for the next ones).

When it is used: one GPU here, one worker GPU, a free slot on the worker, and half of the model plus a tenth fits on each machine (llama-server cannot fit the context to the memory in this mode, so Ollama checks it before). Otherwise the policy decides, e.g. a 156 GB model with this machine half full is split by layers. A model running this way takes a slot of the worker even when it fits here; several models can run with tensor parallelism at once, each on its own slot, but they share the link and the memory bandwidth while they generate at the same time.

### Several models on the worker

The RPC server of llama.cpp serves one client at a time, so the worker runs one RPC server per model, a slot. The first one (`rpc_port`, 50052) always runs; when a model needs the worker and no slot is free, Ollama asks the worker for one (`POST /v1/slots/acquire` on the status port) and the worker starts the next RPC server, up to `max_slots` (3 by default, at most 7). The ports of the slots follow the RPC port and skip the status port: 50052, 50054, 50055. A slot is reserved for the model that got it until its llama-server connects, at most 30 s. A released extra slot is kept for `slot_idle` (1800 s by default) for the next model and then stopped; each idle RPC server holds a GPU context of its own. Set both with `ollama cluster add --max-slots N --slot-idle 30m` (stored in `cluster.json` as `max_slots` and `slot_idle` in seconds, passed again by `ollama cluster upgrade`).

The scheduler sees the worker GPU as one device whichever slot a model uses, so it counts the memory of all models on it, and the worker reports its real free memory until all slots hold a model. `ollama cluster ps` shows the worker as `1 of 3 slots used` and a model on a slot other than the first as `<worker>#1`. `ollama cluster ps` shows `tensor: here ... + <worker> ...`; llama-server reports the split buffers as one device (`Meta()`) with the size each GPU holds, and Ollama counts that size on each machine.

## Watch it in a browser

`http://<ollama host>:11434/cluster` (also `/status`) is a page that refreshes every 2 seconds and shows:

- every machine with free and total memory, how much the loaded models take and the worker state (idle, holding a split model, transport, or why it is not used),
- the loaded models: memory, where they sit (here or split, with the share on each machine), context in use and trained, parallel slots, active requests, when they unload,
- requests running now and the last 100 requests: time, model, path, client, status, duration, bytes sent,
- requests per model since the start and the number of server errors,
- the last server log entries at INFO and above (model loads, splits, fallbacks, errors).

The same data as JSON: `GET /api/cluster/status` and `GET /api/cluster/activity`. Everything is kept in memory only (the last 200 requests and 300 log entries) and starts empty after a restart. The page and the endpoints have no authentication, like the rest of the Ollama API, so they show model names and client addresses to anyone who can reach the port.

Requests that change something are accepted only from the machine Ollama runs on: `PUT /api/cluster/config`, `POST /api/cluster/link`, `POST /api/cluster/relink` and `POST /api/cluster/move` (the `ollama cluster` commands use them). The peer address of the connection must be a loopback address, the Host header an IP address, `localhost` or the machine name, and a request from a browser (with an `Origin` header) is refused. When Ollama runs in Docker on a bridge network (before `add` switches it to host networking), the host reaches it from the bridge gateway: allow that address with `OLLAMA_CLUSTER_ADMIN_ADDRS=172.17.0.1` in the container. Every saved configuration is checked: worker addresses must be IP addresses, the SSH target `user@host`, locations absolute paths outside system directories. Fields that come from clients (path, model, client address) are cut to 256 characters in the request log.

## Move models to another disk

Models pulled from the Ollama library live in the Ollama store (`OLLAMA_MODELS`). A model that is rarely used can move to another location and keep working:

```sh
ollama cluster locations add /mnt/second-disk/models
ollama cl mv qwen3.5:9b gemma4:12b /mnt/second-disk/models
ollama cl mv qwen3.5:9b store                              # back to the Ollama store
```

- Only the large files move (weights, projector, draft); template, parameters and license stay in the store. They go to `<location>/ollama/blobs/sha256-<sum>`, and the blob in the store becomes a link to them, like the links to repository copies. `ollama cluster ls --files` shows where each file is.
- Ollama does the move itself (`POST /api/cluster/move`), so it works also when Ollama runs in Docker and owns the store. Each file is written as `.part`, checked against its sha256 while it is copied and flushed to disk; only then the blob is switched to the link and the old file is removed. Within one disk (and one mount in Docker) the file is hard linked instead of copied. An interrupted move changes nothing.
- The target must be a load location; an archive location is refused because Ollama never loads from it. The model then loads from that disk, so it must be mounted when the model runs; when it is not, the load fails with the name of the missing file, as for repository copies.
- A file shared by several models (e.g. after `ollama cp`) moves for all of them; `mv` names them before it asks. Files of Hugging Face repository copies stay where they are (`copy` and `drop` manage them). A loaded model keeps running from the file it has open.
- `ollama rm` removes only the link: the moved file stays in the location. `ollama cluster doctor` lists such unused files with the command that deletes them.

## Model copies from Hugging Face

```sh
ollama cluster locations add /mnt/fast-nvme
ollama cluster locations add /mnt/second-disk
ollama cluster locations add /mnt/nas/models --archive   # slow: kept, never loaded from
ollama cluster pull unsloth/Qwen3-4B-GGUF:Q4_K_M         # -> hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M
```

- A copy lives in `<location>/hf/<owner>/<repo>/` with the repository paths, so llama.cpp, vLLM or llama-swap can use the same files. `.ollama-cluster.json` in the copy records the files, their sha256 and the Ollama models made from them.
- Hugging Face names every large file by its sha256 and Ollama names blobs the same way, so `blobs/sha256-<sum>` becomes a link to the file in the copy and nothing is stored twice.
- A file is used only when its content has the expected sha256: a link is made or switched only to a file with the blob's content, a downloaded or copied file is checked while it is written (a mismatch removes it), and an existing copy is reused only when its files match the repository listing. A file with the same name and size from another revision, or a truncated file, is never linked. The sums are kept per location in `.ollama-cluster-digests.json` (by path, size and modification time), so an unchanged file is read once.
- `pull` reuses a copy found in any location, downloads only what is missing (resumable `.part` files) to the first location with room for the model plus 20 GB, and picks the F16 projector for vision models.
- Before every load the links are checked: a copy that disappeared (unmounted disk, powered-off node) is replaced by the next location that has it, and a copy in a better location is preferred once it is back.
- `models` lists copies and which one Ollama loads; `copy <repo> <location>` copies a repository (Ollama switches to it when the location is better); `drop <repo> <location>` deletes one copy only when every file of it exists in another copy with the same sha256 (another copy may hold other quantizations); a file Ollama loads needs a copy outside archive locations. If a link cannot be switched, the copy is put back and nothing is deleted.
- `import <hf-cache> [repo...]` turns a Hugging Face cache (`models--owner--repo/snapshots/...`) into copies by moving the files within the same disk and leaving links behind, so tools using the cache keep working. A 140 GB model moves in under a second. Run it as the owner of the cache (for a root-owned cache: as root, e.g. in the cluster image with the disk mounted).

## Measured on two DGX Spark (ASUS Ascent GX10) connected 200 Gb/s

llama.cpp b11351 in Ollama 0.40.3-cluster, every model from the Ollama store as installed, context 32768 per slot, 256 generated tokens, generation speed of one warm run (model already loaded; measured with the earlier version of `bench`, before it reported pp512/tg128). "Load" is the cold start. "2 nodes" forces the split with `cluster_split: true`, so it also shows the price of the split for models that fit on one machine; Ollama splits on its own only what does not fit. Measured 2026-10-14 with `ollama cluster bench <model> --json`, one model at a time, with the company traffic paused; embedding models are left out. RDMA (RoCEv2) between the machines.

| Model | Size | Params, quant | 1 node: load | 1 node: tok/s | 2 nodes: load | 2 nodes: tok/s | 2 nodes: memory here + worker |
|---|---:|---|---:|---:|---:|---:|---|
| `llama3.1:8b` | 4.9 GB | 8.0B, Q4_K_M | 6 s | 43.1 | 9 s | 33.2 | 12.8 + 15.5 GB |
| `ornith:9b` | 5.6 GB | 9.0B, Q4_K_M | 5 s | 38.1 | 8 s | 31.6 | 3.8 + 3.4 GB |
| `qwen3.5:9b` | 6.6 GB | 9.7B, Q4_K_M | 6 s | 36.9 | 9 s | 29.0 | 3.6 + 3.8 GB |
| `gemma4:e2b` | 7.2 GB | 5.1B, Q4_K_M | 10 s | 106.6 | 9 s | 44.1 | 6.7 + 2.2 GB |
| `gemma4:e4b` | 9.6 GB | 8.0B, Q4_K_M | 9 s | 59.5 | 10 s | 27.8 | 5.0 + 3.4 GB |
| `gpt-oss:20b` | 13.8 GB | 20.9B, MXFP4 | 8 s | 58.5 | 19 s | 41.3 | 7.1 + 7.9 GB |
| `f0rc3ps/nu11secur1tyAI4:latest` (num_gpu 0 in its Modelfile: CPU only, never split) | 15.2 GB | 7.6B, F16 | 14 s | 5.5 | - | - | - |
| `qwen3.5:27b` | 17.4 GB | 27.8B, Q4_K_M | 8 s | 12.3 | 24 s | 11.6 | 9.0 + 10.3 GB |
| `qwen3.6:27b` | 17.4 GB | 27.8B, Q4_K_M | 9 s | 12.3 | 23 s | 11.3 | 9.0 + 10.3 GB |
| `qwen3.8:27b` | 17.7 GB | 27.3B, Q4_K_M | 9 s | 25.2 | 25 s | 21.3 | 9.0 + 10.8 GB |
| `gemma4:26b` | 18.0 GB | 25.8B, Q4_K_M | 10 s | 66.9 | 26 s | 46.3 | 10.2 + 12.2 GB |
| `muse-glimmer:30b` | 18.2 GB | 27.9B, Q4_K_M | 9 s | 12.3 | 25 s | 11.4 | 9.4 + 10.5 GB |
| `north-mini-code-1.0:latest` | 18.6 GB | 30.5B, Q4_K_M | 9 s | 82.6 | 26 s | 51.3 | 11.0 + 12.1 GB |
| `glm-4.7-flash:latest` | 19.0 GB | 29.9B, Q4_K_M | 8 s | 64.8 | 26 s | 45.2 | 13.8 + 15.7 GB |
| `gemma4:31b` | 19.9 GB | 31.3B, Q4_K_M | 11 s | 10.7 | 29 s | 9.7 | 16.1 + 18.2 GB |
| `laguna-xs-2.1:latest` | 20.3 GB | 33.4B, Q4_K_M | 8 s | 89.4 | 27 s | 57.6 | 11.2 + 12.5 GB |
| `ornith:35b` | 21.2 GB | 34.7B, Q4_K_M | 10 s | 74.2 | 30 s | 51.7 | 10.6 + 12.0 GB |
| `qwen3.5:35b` | 23.9 GB | 36.0B, Q4_K_M | 10 s | 72.1 | 32 s | 49.7 | 10.5 + 13.6 GB |
| `qwen3.6:35b` | 23.9 GB | 36.0B, Q4_K_M | 10 s | 73.5 | 32 s | 50.7 | 10.5 + 13.6 GB |
| `gpt-oss:120b` | 65.4 GB | 116.8B, MXFP4 | 19 s | 41.7 | 1 min 22 s | 33.1 | 30.4 + 36.3 GB |
| `qwen3.5:122b` | 81.4 GB | 125.1B, Q4_K_M | 23 s | 29.4 | 1 min 40 s | 25.2 | 35.8 + 45.2 GB |
| `hf.co/unsloth/Qwen3.5-397B-A17B-GGUF:UD-IQ3_XXS` | 141.3 GB | 396.3B, IQ3_XXS | does not fit | does not fit | 3 min 8 s | 15.3 | 64.6 + 77.8 GB |

A model that fits on one machine is faster there, which is why the default policy splits only what does not fit. Tool calls work on the split 397B model.

### The whole model on the worker

Same settings, `ollama cluster bench <model> --only worker`: the model gets the placement rule `worker` for the run, so it sits entirely on the second machine and is driven from the first one ("worker only"); the 397B model does not fit there and is split with the worker filled first. "Change" compares with the same model entirely on the first machine.

| Model | Size | Placement | 1 node: tok/s | worker: load | worker: tok/s | change | memory here + worker |
|---|---:|---|---:|---:|---:|---:|---|
| `llama3.1:8b` | 4.9 GB | worker only | 43.1 | 8 s | 35.2 | -18% | 0.0 + 26.7 GB |
| `ornith:9b` | 5.6 GB | worker only | 38.1 | 9 s | 31.9 | -16% | 0.0 + 6.4 GB |
| `qwen3.5:9b` | 6.6 GB | worker only | 36.9 | 9 s | 31.8 | -14% | 0.0 + 6.6 GB |
| `gemma4:e2b` | 7.2 GB | worker only | 106.6 | 5 s | 67.9 | -36% | 0.0 + 2.4 GB |
| `gemma4:e4b` | 9.6 GB | worker only | 59.5 | 8 s | 44.3 | -26% | 0.0 + 4.2 GB |
| `gpt-oss:20b` | 13.8 GB | worker only | 58.5 | 21 s | 45.6 | -22% | 0.0 + 13.4 GB |
| `qwen3.5:27b` | 17.4 GB | worker only | 12.3 | 44 s | 11.7 | -5% | 0.0 + 18.4 GB |
| `qwen3.6:27b` | 17.4 GB | worker only | 12.3 | 45 s | 11.7 | -5% | 0.0 + 18.4 GB |
| `qwen3.8:27b` | 17.7 GB | worker only | 25.2 | 34 s | 21.4 | -15% | 0.0 + 17.5 GB |
| `gemma4:26b` | 18.0 GB | worker only | 66.9 | 35 s | 50.5 | -25% | 0.0 + 20.6 GB |
| `muse-glimmer:30b` | 18.2 GB | worker only | 12.3 | 34 s | 11.7 | -5% | 0.0 + 17.8 GB |
| `north-mini-code-1.0:latest` | 18.6 GB | worker only | 82.6 | 37 s | 58.5 | -29% | 0.0 + 21.4 GB |
| `glm-4.7-flash:latest` | 19.0 GB | worker only | 64.8 | 53 s | 48.9 | -25% | 0.0 + 27.9 GB |
| `gemma4:31b` | 19.9 GB | worker only | 10.7 | 56 s | 10.1 | -6% | 0.0 + 32.3 GB |
| `laguna-xs-2.1:latest` | 20.3 GB | worker only | 89.4 | 55 s | 60.7 | -32% | 0.0 + 22.1 GB |
| `ornith:35b` | 21.2 GB | worker only | 74.2 | 59 s | 55.5 | -25% | 0.0 + 21.8 GB |
| `qwen3.5:35b` | 23.9 GB | worker only | 72.1 | 1 min 4 s | 54.7 | -24% | 0.0 + 23.4 GB |
| `qwen3.6:35b` | 23.9 GB | worker only | 73.5 | 1 min 2 s | 57.0 | -22% | 0.0 + 23.4 GB |
| `gpt-oss:120b` | 65.4 GB | worker only | 41.7 | 2 min 54 s | 36.5 | -12% | 0.0 + 65.1 GB |
| `qwen3.5:122b` | 81.4 GB | worker only | 29.4 | 3 min 31 s | 25.3 | -14% | 0.0 + 80.1 GB |
| `hf.co/unsloth/Qwen3.5-397B-A17B-GGUF:UD-IQ3_XXS` | 141.3 GB | worker first | does not fit | 4 min 41 s | 11.5 | - | 19.0 + 122.5 GB |

A model on the worker alone is always slower than the same model here: slow dense models lose 5-6%, big ones 12-15%, fast small MoE models 22-36%, because every token goes back over the link. It pays off only when this machine has no room, or when this machine is busy with another model at the same moment.

### After the merge with upstream main (llama.cpp b11669)

Ollama 0.40.4-cluster-24bcdd6f (upstream `main` of 2026-10-17 plus this fork), llama.cpp b11669, the same two machines, RDMA (RoCEv2, MTU 1024). `ollama cluster bench <model> --json` with its defaults: context 32768, pp512 and tg128, warm runs are the mean ± standard deviation of 3, tokens/s. Measured 2026-10-18, one model at a time; unlike the table above the company traffic was **not** paused, so another model (`qwen3.8:27b`, 17.5 GB) was answering on the first machine during the runs. The last column is generation on 0.40.3 from the tables above (256 tokens, earlier `bench`), for comparison.

| Model | Placement | Load | pp512 warm | tg128 warm | Memory here + worker | tok/s on 0.40.3 |
|---|---|---:|---:|---:|---|---:|
| `llama3.1:8b` | this machine | 5 s | 2925.0 ± 8.8 | 43.2 ± 0.5 | 31.0 + 0 GB | 43.1 |
| | split | 9 s | 2728.0 ± 43.8 | 33.8 ± 0.4 | 15.6 + 17.3 GB | 33.2 |
| | worker only | 10 s | 2740.9 ± 44.1 | 34.8 ± 0.7 | 0 + 31.0 GB | 35.2 |
| `qwen3.6:35b` | this machine | 10 s | 2465.4 ± 12.7 | 72.4 ± 1.4 | 23.5 + 0 GB | 73.5 |
| | split | 31 s | 2120.5 ± 51.5 | 51.8 ± 2.7 | 11.1 + 13.1 GB | 50.7 |
| | worker only | 61 s | 1960.7 ± 59.1 | 56.7 ± 3.1 | 0 + 23.4 GB | 57.0 |
| `gpt-oss:120b` | this machine | 18 s | 2193.0 ± 16.8 | 42.2 ± 0.6 | 64.7 + 0 GB | 41.7 |
| | split | 1 min 20 s | 2053.9 ± 58.0 | 34.1 ± 0.5 | 32.2 + 34.8 GB | 33.1 |
| | worker only | 2 min 7 s | 1953.4 ± 100.8 | 35.4 ± 1.3 | 0 + 64.7 GB | 36.5 (load 2 min 54 s) |
| `qwen3.8-flash-next:125b-a6b-q4` (112.2 GB, qwen4exp, 6B active) | split | 2 min 18 s | 751.5 ± 18.9 | 23.0 ± 0.6 | 40.3 + 46.5 GB | 22.2-23.7 (context 256k) |
| `deepseek-v4-flash:0731-mxfp4` (156.4 GB, MXFP4) | split | 3 min 29 s | 508.0 ± 11.4 | 14.2 ± 0.2 | 73.6 + 83.0 GB | - |

Generation and load are the same as on 0.40.3 within the noise, so the merge did not slow the fork down; loading the whole `gpt-oss:120b` on the worker got faster. The Qwen3.5-397B files were removed from the test machines before this run, so it was not measured again.

## Known limits

- The RPC server and the status port have no authentication: keep the worker on a direct cable and add the firewall rule. With `--allow-lan` both ports are open on the local network too, limited to this machine only by the firewall rule. Whoever reaches the status port can run models on the worker; what it cannot do is listed in [A model that runs on the worker itself](#a-model-that-runs-on-the-worker-itself).
- A model loaded through RPC stays on the route it started on (a runner of its own on the worker does not: its requests take the route that is up). Unplugging the cable under a model loaded over it, or plugging a USB-C cable in again so that it gets other addresses, closes nothing on the connection. After 6 seconds without the route both sides give the model up: the worker stops its RPC server and frees the memory, and this machine stops the runner of the model, so a request in flight fails instead of waiting until TCP gives up. The next request loads the model again: over the cable when it is back, over the local network when the worker was added with `--allow-lan`, else on this machine. A link that comes back within the 6 seconds is left alone.
- One request is not made faster by the second machine; several at once are ([The same model on both machines](#the-same-model-on-both-machines)).
- The cluster places models that llama-server runs, that is GGUF files. A model the Ollama library ships as safetensors for Ollama's own engine (`qwen3.5:4b` on a Mac, November 2026) has no such file; its GGUF from Hugging Face works: `ollama pull hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M`.
- A model placed on the worker only by the policy `worker-first` or the rule `worker` does not fall back to this machine when the worker cannot take it at start; the request fails and the next one is placed again. A model that `auto` placed whole on the worker loads on this machine instead when it fits here (also after unloading idle models), and `auto` keeps it off that worker for 10 minutes; one that does not fit here fails with the worker's error. A split model falls back to this machine as before. When the worker's runner of such a model ends on its own while the worker stays reachable (out of memory there, a crash), the request in flight fails once and `auto` keeps the model off that worker for 10 minutes as well.
- When the worker stops while a split model is loaded, the request in flight fails once; the next request loads the model on this machine.
- Loading over RPC is slower than from a local disk (the weights travel over the link at about 0.5 GB/s, and no faster than the cable: a USB 2.0 cable between two Macs is 480 Mb/s).
- One worker holds one split model at a time.
- Models are split by layers unless tensor parallelism is on for them ([Tensor parallelism](#tensor-parallelism)). `--split-mode row` does not work with RPC devices.
- With tensor parallelism the worker listens for the RPC server of this machine on its RPC port + 1000 on all addresses while the model loads; the firewall rule of `ollama cluster add` covers these ports together with the RPC ports of all slots and the status port. A rule from an earlier version covers only the first RPC port and the status port; `ollama cluster upgrade` replaces it (asking for sudo on the worker when needed), and `ollama cluster doctor` reports it as outdated and prints the command that replaces it. Loading takes a little longer than split by layers (DeepSeek-V4-Flash 156 GB: 3 min 44 s against 3 min 30 s).
- The Docker image is built for DGX Spark (arm64, CUDA 13, compute capability 12.1); other machines run a native build.

### Tensor parallel in newer llama.cpp

[ggml-org/llama.cpp#26610](https://github.com/ggml-org/llama.cpp/pull/26610) (merged 2026-10-06, in b11521 and later, so in Ollama 0.40.4) adds a server-to-server all-reduce for tensor parallel over RPC: both machines run an RPC server and the client drives them as `-dev RPC0/RPC1 -sm tensor`. Measured with plain llama-bench (llama.cpp b11580, `-fa 1 -p 512 -n 128`, tokens/s, mean ± standard deviation) on the same two DGX Spark (ASUS Ascent GX10) connected 200 Gb/s with RDMA, 2026-10-14:

| Model | Test | 1 node | layer split (as this fork) | tensor parallel | tensor vs 1 node |
|---|---|---:|---:|---:|---:|
| `llama3.1:8b` Q4_K_M | pp512 | 3057.47 ± 32.23 | 2851.33 ± 41.66 | 2751.94 ± 62.42 | 0.90x |
| | tg128 | 44.99 ± 0.12 | 37.99 ± 2.29 | 64.42 ± 0.50 | 1.43x |
| `qwen3.8:27b` Q4_K_M | pp512 | 816.58 ± 10.28 | 792.66 ± 14.90 | 916.34 ± 0.18 | 1.12x |
| | tg128 | 12.36 ± 0.00 | 11.49 ± 0.00 | 20.52 ± 0.03 | 1.66x |
| `Qwen3.5-397B-A17B` UD-IQ3_XXS | pp512 | does not fit | 310.33 ± 8.20 | 326.61 ± 25.71 | 1.05x vs layer |
| | tg128 | does not fit | 16.09 ± 0.05 | 18.02 ± 0.06 | 1.12x vs layer |

Generation of dense models gets 1.4-1.7x faster than on one machine; the large MoE model gains 12% over the layer split, since it reads few weights per token. Prompt processing changes little. Several Ollama blobs do not load in plain llama.cpp b11580 (`gptoss`, `glm4moelite`, and the qwen35moe and gemma4 files of the Ollama library), so they were not measured there; the llama-server of Ollama loads them.

Since 2026-10-18 `ollama cluster` uses it ([Tensor parallelism](#tensor-parallelism)). Measured through Ollama 0.40.4-cluster (llama.cpp b11669) with `ollama cluster bench <model> --only here,split,tensor`, context 32768, warm runs: mean ± standard deviation of 3, tokens/s; the same two DGX Spark (ASUS Ascent GX10) connected 200 Gb/s with RDMA, 2026-10-18. The company traffic ran on the first machine meanwhile, through a separate Ollama, so the numbers carry some noise. `qwen3.8:27b` runs with the MTP draft of the Ollama library model, as Ollama starts it.

| Model | Placement | Load | pp512 warm | tg128 warm | Memory here + worker | tg vs this machine |
|---|---|---:|---:|---:|---|---:|
| `qwen3.8:27b` | this machine | 8 s | 689.9 ± 2.1 | 24.4 ± 0.1 | 17.6 + 0 GB | |
| | split by layers | 23 s | 613.6 ± 31.3 | 21.4 ± 0.3 | 9.4 + 10.4 GB | 0.88x |
| | tensor parallel | 27 s | 611.1 ± 6.3 | 34.7 ± 0.5 | 8.9 + 9.4 GB | 1.42x |
| `gpt-oss:120b` | this machine | 18 s | 2216.4 ± 3.5 | 42.7 ± 0.3 | 64.5 + 0 GB | |
| | split by layers | 1 min 18 s | 2009.9 ± 67.1 | 33.8 ± 0.6 | 31.5 + 33.9 GB | 0.79x |
| | tensor parallel | 1 min 26 s | 2021.6 ± 42.1 | 58.1 ± 1.6 | 32.4 + 32.4 GB | 1.36x |
| DeepSeek-V4-Flash-0731 MXFP4, 156 GB | this machine | does not fit | | | | |
| | split by layers | 3 min 30 s | 500.8 ± 5.3 | 14.5 ± 0.0 | 74.0 + 83.2 GB | |
| | tensor parallel | 3 min 44 s | 576.8 ± 4.7 | 21.4 ± 0.1 | 79.4 + 79.4 GB | 1.47x vs layers |

Tensor parallel generates 1.4x faster than one machine and 1.5-1.7x faster than the layer split; prompt processing stays at the level of the layer split, 10% below one machine for the models that fit here; loading takes a few seconds more than the layer split. A manual run of llama-server with the same arguments gave llama3.1:8b 57-60 tok/s against 43.3 on one machine. The memory column of the run used a build that counted half of the split buffers; the table shows the corrected values.
