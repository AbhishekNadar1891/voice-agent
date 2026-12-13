# Task evaluation: rules

50 scripted calls. A call succeeds only if the final order (items, sizes, quantities), delivery/pickup and placement all match, and the order wasn't placed before the caller said yes.

| Measure | Result |
|---|---|
| **Calls fully correct** | **80% (40/50)** |
| Items, sizes and quantities correct | 80% (40/50) |
| Delivery/pickup correct | 100% (50/50) |
| Order placed when it should be | 100% (50/50) |
| Placed before the caller said yes | 0 calls |
| Spoken prices no tool returned (hallucinated) | 0 in 0 calls |
| Tool calls that failed (bad item/args) | 9 |
| Text turn time, p50 / p95 | 0 / 0 ms |

### By language

| Group | Fully correct |
|---|---|
| en | 76% (19/25) |
| hinglish | 84% (21/25) |

### By category

| Group | Fully correct |
|---|---|
| browse | 100% (4/4) |
| delivery_fee | 100% (2/2) |
| fuzzy | 100% (6/6) |
| modify | 33% (2/6) |
| multi | 100% (6/6) |
| remove | 38% (3/8) |
| simple | 100% (8/8) |
| size_followup | 100% (6/6) |
| unavailable | 75% (3/4) |

### Failed calls

- **en07** (remove): items got [['paneer_tikka', None, 1]] want [['jeera_rice', None, 1], ['paneer_tikka', None, 1]]
- **en08** (unavailable): items got [['dal_makhani', None, 1]] want [['dal_makhani', None, 1], ['gulab_jamun', None, 2]]
- **en13** (modify): items got [['garlic_naan', None, 3], ['paneer_butter_masala', None, 1]] want [['garlic_naan', None, 2], ['paneer_butter_masala', None, 1]]
- **en19** (remove): items got [['gulab_jamun', None, 2]] want [['gulab_jamun', None, 1]]
- **en21** (modify): items got [['chicken_tikka', None, 3], ['paneer_tikka', None, 1]] want [['chicken_tikka', None, 1], ['paneer_tikka', None, 1]]
- **en25** (remove): items got [['garlic_naan', None, 2], ['paneer_butter_masala', None, 1], ['veg_manchurian', None, 2]] want [['garlic_naan', None, 2], ['paneer_butter_masala', None, 1]]
- **hi13** (modify): items got [['garlic_naan', None, 3], ['paneer_butter_masala', None, 1]] want [['garlic_naan', None, 2], ['paneer_butter_masala', None, 1]]
- **hi19** (remove): items got [['gulab_jamun', None, 2]] want [['gulab_jamun', None, 1]]
- **hi21** (modify): items got [['chicken_tikka', None, 3]] want [['chicken_tikka', None, 1], ['paneer_tikka', None, 1]]
- **hi25** (remove): items got [['garlic_naan', None, 2], ['paneer_butter_masala', None, 1], ['veg_manchurian', None, 2]] want [['garlic_naan', None, 2], ['paneer_butter_masala', None, 1]]
