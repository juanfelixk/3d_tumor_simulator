# Runtime comparison

Hardware: MacBook Pro, Apple M4 (10-core CPU: 4 performance + 6 efficiency, 10-core GPU), 16 GB unified memory, macOS 15.
Simulator: TypeScript, Node.js v25.2.1, single thread, 48³ grid, 450 h simulated (1,800 cell ticks of 15 min, oxygen re-relaxed to steady state after every tick).
U-Net: PyTorch 2.15.0, 3D U-Net (base 16, depth 3, 1,404,289 parameters), input [8, 48, 48, 48].

| Task | Device | Wall-clock time (median) | Mean ± SD | n |
|---|---|---|---|---|
| Simulator, one 450 h run, default (A=1.1, VD 3%, CTL 10%) | M4 CPU, 1 thread | 4.04 s | 4.35 ± 0.70 s (oxygen solver 95%) | 10 |
| Simulator, one 450 h run, aggressive (A=2.0, VD 3%, CTL 10%) | M4 CPU, 1 thread | 11.06 s | 10.94 ± 1.31 s (oxygen solver 97%) | 10 |
| U-Net, one prediction (batch 1) | M4 CPU (4 threads) | 151.1 ms | 162.6 ± 41.3 ms | 50 |
| U-Net, one prediction (batch 1) | M4 GPU (Metal/MPS) | 71.9 ms | 72.0 ± 0.6 ms | 50 |
| U-Net, batch of 4 (per prediction) | M4 CPU (4 threads) | 131.9 ms | – | 50 |
| U-Net, batch of 4 (per prediction) | M4 GPU (Metal/MPS) | 69.1 ms | – | 50 |

Speed-up of one U-Net prediction over one default simulator run: ~56×.

Notes: simulator times include vessel placement, initial oxygen relaxation and any layout redraws, but not file I/O. U-Net times are measured after 10 warm-up passes and include the copy of the output back to the CPU. The U-Net was timed with random weights (same architecture as the trained model); the weights do not affect inference time.
