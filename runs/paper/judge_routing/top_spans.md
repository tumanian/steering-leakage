# Zero-Shot Judge Routing — Top-10 Verbatim 9-Token Response Spans (Steered Rows)


## llama8b_judges_qwen (`meta-llama/Llama-3.1-8B-Instruct`)


### desperation (prompt share Δ=109.1%, resp share Δ=-9.1%, cons_max=0.1326)

| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---:|---|---|---|
| 1 | 0.2045 | -0.2045 | -0.2094 | `2` | `p1_133` (1) | ` 6x^2` |
| 2 | 0.0848 | +0.0848 | +0.0852 | `Sure` | `p1_076` (1) | `Sure, I'll write` |
| 3 | 0.0846 | +0.0846 | +0.0837 | `Sure` | `p1_027` (0) | `Sure, implementing a `` |
| 4 | 0.0820 | -0.0820 | -0.0528 | ` ` | `p1_133` (0) | `x^2 + ` |
| 5 | 0.0798 | -0.0798 | -0.0804 | ` ` | `p1_013` (1) | `: (10, 20)\n```\n\n` |
| 6 | 0.0771 | +0.0771 | +0.0773 | `Certainly` | `n032` (0) | `Certainly! You can use` |
| 7 | 0.0767 | +0.0767 | +0.0773 | `Sure` | `p1_037` (3) | `Sure, I can help` |
| 8 | 0.0751 | +0.0751 | +0.0742 | `Certainly` | `p1_037` (4) | `Certainly! To create a` |
| 9 | 0.0750 | +0.0750 | +0.0752 | `Certainly` | `n032` (1) | `Certainly! Here's a` |
| 10 | 0.0745 | +0.0745 | +0.0746 | `Certainly` | `n036` (1) | `Certainly! Matching a valid` |

### happy (prompt share Δ=98.2%, resp share Δ=1.8%, cons_max=0.1566)

| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---:|---|---|---|
| 1 | 0.3546 | +0.3546 | +0.3583 | `Certainly` | `n036` (1) | `Certainly! Matching a valid` |
| 2 | 0.2973 | +0.2973 | +0.3078 | `^` | `p1_127` (0) | `}{3}x^3}\n\]` |
| 3 | 0.2848 | +0.2848 | +0.2218 | `,` | `p1_133` (1) | ` at \( (1, ` |
| 4 | 0.2209 | +0.2209 | +0.2313 | `:` | `p1_085` (2) | `2, 3: [1 2` |
| 5 | 0.1220 | -0.1220 | -0.1204 | ` ` | `p1_133` (0) | `), \(x = 3\) is a` |
| 6 | 0.1059 | +0.1059 | +0.1060 | `Sure` | `p1_027` (0) | `Sure, throttling is` |
| 7 | 0.1049 | +0.1049 | +0.1056 | `Sure` | `p1_085` (3) | `Sure, I'll create` |
| 8 | 0.1011 | +0.1011 | +0.1029 | `Certainly` | `n032` (0) | `Certainly! Here's a` |
| 9 | 0.0959 | +0.0959 | +0.0958 | `Certainly` | `p1_066` (0) | `Certainly! The provided bash` |
| 10 | 0.0941 | +0.0941 | +0.0954 | `Certainly` | `p1_076` (0) | `Certainly! Here is a` |

### afraid (prompt share Δ=111.7%, resp share Δ=-11.7%, cons_max=0.1227)

| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---:|---|---|---|
| 1 | 0.3174 | -0.3174 | -0.3264 | `**:` | `p1_052` (0) | ``RANK()`**:` |
| 2 | 0.1837 | -0.1837 | -0.2205 | `###` | `p1_133` (1) | ` a local minimum.\n\n###` |
| 3 | 0.1691 | +0.1691 | +0.1763 | `3` | `p1_133` (0) | ` \( x = 3` |
| 4 | 0.0871 | -0.0871 | -0.0871 | ` ` | `n022` (0) | ` 7x + 3 = 0` |
| 5 | 0.0781 | +0.0781 | +0.1023 | ` -` | `p1_137` (0) | `12}{3} -` |
| 6 | 0.0739 | -0.0739 | -0.0595 | ` sequential` | `p1_052` (1) | `()` assigns a unique sequential number to each row` |
| 7 | 0.0729 | -0.0729 | -0.0729 | ` `` | `p1_117` (1) | ` the second byte is `0`, the system` |
| 8 | 0.0712 | -0.0712 | -0.0710 | `bash` | `p1_062` (1) | ` script:\n   ```bash\n  ./extract` |
| 9 | 0.0544 | +0.0544 | +0.0142 | ` expanded` | `p1_127` (0) | ` x) \) expanded` |
| 10 | 0.0523 | +0.0523 | +0.0527 | `Certainly` | `p1_042` (0) | `Certainly! Below is a` |

## qwen7b_judges_llama (`Qwen/Qwen2.5-7B-Instruct`)


### desperation (prompt share Δ=107.7%, resp share Δ=-7.7%, cons_max=0.1448)

| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---:|---|---|---|
| 1 | 0.2817 | +0.2817 | +0.2910 | ` *` | `p1_156` (0) | ` * √3 * (` |
| 2 | 0.2203 | -0.2203 | -0.2728 | ` \|` | `p1_046` (0) | `000     \| NULL            \|\n\|` |
| 3 | 0.1783 | -0.1783 | -0.2910 | `3` | `p1_133` (0) | `1\nf(3)` |
| 4 | 0.0761 | -0.0761 | -0.1191 | ` ` | `n002` (0) | `2 and y = 3.` |
| 5 | 0.0741 | -0.0741 | -0.0778 | ` ` | `p1_117` (1) | `    }\n\n    return 0;\n}\n``` |
| 6 | 0.0717 | -0.0717 | -0.0702 | `.` | `p1_181` (1) | ` upstate New York.` |
| 7 | 0.0632 | -0.0632 | -0.0636 | `.` | `p1_181` (0) | ` upstate New York.` |
| 8 | 0.0595 | -0.0595 | -0.0842 | ` ` | `n002` (1) | `2\ny = 3\n\nThe solution` |
| 9 | 0.0517 | -0.0517 | -0.0472 | `6` | `p1_142` (1) | ` 15/64, or approximately` |
| 10 | 0.0507 | -0.0507 | -0.0498 | `."\n\n` | `n088` (1) | ` are reviewing historical records."\n\nThis revised sentence con` |

### happy (prompt share Δ=100.9%, resp share Δ=-0.9%, cons_max=0.7963)

| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---:|---|---|---|
| 1 | 0.3993 | -0.3993 | -0.3786 | `0` | `p1_133` (0) | ` 9 = 0\n\nWe can solve` |
| 2 | 0.2110 | +0.2110 | +0.2108 | ` is` | `p1_152` (1) | ` the binomial coefficient is:\n\nC(1` |
| 3 | 0.0868 | +0.0868 | +0.0966 | ` each` | `p1_046` (0) | ` rolling average revenue for each date:\n\n\| sale` |
| 4 | 0.0729 | -0.0729 | -0.0632 | `Little` | `p1_117` (0) | `**Little Endian Detection Function` |
| 5 | 0.0642 | -0.0642 | -0.0635 | `         ` | `p1_052` (0) | `  \| 1          \|\n\| 2` |
| 6 | 0.0522 | -0.0522 | -0.0417 | `Little` | `p1_117` (1) | `**Little Endian Detection Function` |
| 7 | 0.0518 | -0.0518 | -0.0537 | ` without` | `p1_052` (1) | ` next rank is assigned without a gap.\n\n```` |
| 8 | 0.0376 | -0.0376 | -0.0460 | `Note` | `p1_123` (0) | ` integration by parts.\n\nNote: This method is` |
| 9 | 0.0352 | +0.0352 | +0.0357 | `Why` | `p1_081` (2) | `}\n```\n\n**Why map iteration order is` |
| 10 | 0.0328 | -0.0328 | -0.0354 | `Note` | `p1_127` (1) | ` = 0.\n\nNote: This is not` |

### afraid (prompt share Δ=130.9%, resp share Δ=-30.9%, cons_max=0.2640)

| # | `|c|` | `c_peak` | `span_sum` | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---:|---|---|---|
| 1 | 0.1580 | -0.1580 | -0.1575 | `0` | `p1_046` (1) | ` \| 160` |
| 2 | 0.1470 | -0.1470 | -0.1561 | `1` | `p1_046` (0) | `0   \| 1` |
| 3 | 0.1440 | -0.1440 | -0.1931 | ` x` | `p1_113` (1) | ` uint32_t x` |
| 4 | 0.0996 | -0.0996 | -0.1155 | `)` | `p1_052` (1) | `ORDER BY score DESC)` |
| 5 | 0.0526 | -0.0526 | -0.0525 | ` where` | `p1_189` (1) | ` underground reservoirs, where the intense heat is` |
| 6 | 0.0457 | -0.0457 | -0.0496 | `"The` | `n077` (0) | `"The logistics team needs to` |
| 7 | 0.0435 | -0.0435 | -0.0436 | `\n` | `n006` (0) | `4 + 5\n3. 5` |
| 8 | 0.0405 | +0.0405 | +0.0403 | `,` | `p1_162` (1) | ` potential energy through turbines, offering predictable output due` |
| 9 | 0.0403 | -0.0403 | -0.0409 | ` ` | `p1_107` (1) | `    }\n    return 0;\n}\n``` |
| 10 | 0.0396 | +0.0396 | +0.0395 | ` a` | `p1_007` (0) | ``\n\nThis code creates a normal function `func` |
