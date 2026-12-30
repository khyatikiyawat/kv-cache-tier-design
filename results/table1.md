| trace | T | requests | sessions | turns med (max) | prompt med (max) | output med (max) | span | achievable reuse | blocks accessed once | LRU 50 % | LRU 90 % | LRU 100 % | footprint |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Coding-agent | 512 | 11.5 k | 80 | 99 (1.0 k) | 80.0 k (196.5 k) | 26 (7.2 k) | 37 min (median per session) | 98.8 % | 1 % | 19 GB | 28 GB | 36 GB | 19 GB |
| MC conversation | 512 | 12.0 k | -- | -- | 6.9 k (126.2 k) | 350 (2.0 k) | 59 min | 36.6 % | 76 % | 783 GB | 2.9 TB | 14.5 TB | 763 GB |
| MC synthetic | 512 | 4.0 k | -- | -- | 11.6 k (191.4 k) | 69 (893) | 17 min | 64.0 % | 58 % | 587 GB | 1.9 TB | 3.8 TB | 1.2 TB |
| MC toolagent | 512 | 23.6 k | -- | -- | 6.3 k (126.2 k) | 30 (2.0 k) | 59 min | 55.3 % | 78 % | 7 GB | 1.5 TB | 14.4 TB | 541 GB |
| BL coder | 16 | 43.0 k | 26.4 k | 1 (54) | 4.5 k (25.8 k) | 469 (35.0 k) | 2.0 h | 66.4 % | 61 % | 45 GB | 1.3 TB | 14.6 TB | 0.99 TB |
| BL thinking | 16 | 10.8 k | 9.6 k | 1 (16) | 3.7 k (51.6 k) | 1.7 k (76.0 k) | 2.0 h | 46.2 % | 86 % | 9 GB | 155 GB | 4.7 TB | 93 GB |
| BL traceA | 16 | 43.1 k | 23.1 k | 1 (37) | 1.0 k (89.3 k) | 376 (8.0 k) | 2.0 h | 57.8 % | 55 % | 190 GB | 951 GB | 7.4 TB | 598 GB |
| BL traceB | 16 | 172.8 k | 172.8 k | 1 (1) | 574 (66.4 k) | 39 (8.2 k) | 2.0 h | 53.4 % | 97 % | 10 GB | 193 GB | 13.2 TB | 174 GB |

Capacities are binary (1 GB = 2^30 B, 1 TB = 2^40 B), as in the paper; bandwidths are decimal (1 GB/s = 10^9 B/s).
