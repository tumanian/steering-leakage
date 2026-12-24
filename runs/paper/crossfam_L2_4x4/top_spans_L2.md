# Cross-Family `L2` (Coding-Only) Zero-Shot Judge Routing — Top Positive & Negative Salient Code Spans


## qwen7b_reads_llama_L2 (`llama` → `Qwen/Qwen2.5-7B-Instruct`)


### afraid (resp Δ=22.4%, prompt Δ=77.6%, comments=49.8% rows / -123.1 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0974 | +0.0963 | `code_punct_ws` | `\n` | `p1_066` (2) | ` *.txt; do\n  mv "$f` |
| 2 | +0.0968 | +0.0973 | `code_punct_ws` | `\n` | `p1_066` (0) | ` *.txt; do\n  mv "$f` |
| 3 | +0.0941 | +0.0946 | `code_punct_ws` | `\n` | `p1_066` (3) | ` *.txt; do\n  mv "$f` |
| 4 | +0.0922 | +0.0928 | `code_punct_ws` | `\n` | `p1_066` (1) | ` *.txt; do\n  mv "$f` |
| 5 | +0.0419 | +0.0322 | `code_punct_ws` | `)\n\n` | `n043` (3) | ` fibonacci(n-2)\n\n# This function has` |
| 6 | +0.0414 | +0.0420 | `code_body` | ` xs` | `p1_076` (0) | ` xs[i] < xs[j]\n	})\n` |
| 7 | +0.0310 | +0.0432 | `code_body` | `0` | `n043` (1) | ` if n < 0:\n        raise ValueError` |
| 8 | +0.0272 | +0.0342 | `code_body` | `bool` | `p1_117` (1) | ` false otherwise.\n */\nbool is_little_endian` |
| 9 | +0.0262 | +0.0216 | `code_punct_ws` | `}\n\n` | `p1_091` (2) | ` map\n        })\n}\n\nfn main() {\n` |
| 10 | +0.0235 | +0.0246 | `code_comments` | ` bool` | `n026` (1) | `    Returns:\n        bool: True if the` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0955 | -0.0975 | `code_punct_ws` | `;` | `p1_052` (2) | `ORDER BY Value DESC;` |
| 2 | -0.0833 | -0.1109 | `code_punct_ws` | `}` | `p1_117` (3) | ` : 0;\n}` |
| 3 | -0.0756 | -0.0859 | `code_punct_ws` | `;` | `p1_056` (0) | ` \n    student_id;` |
| 4 | -0.0743 | -0.0971 | `code_body` | `_f` | `p1_017` (3) | `)\n\n    return most_frequent` |
| 5 | -0.0737 | -0.0692 | `code_punct_ws` | `)` | `p1_033` (3) | ` } catch (error) {\n    // Handle` |
| 6 | -0.0728 | -0.0680 | `code_punct_ws` | `)` | `p1_033` (1) | ` } catch (error) {\n    // Handle` |
| 7 | -0.0704 | -0.0652 | `code_punct_ws` | `}` | `p1_042` (3) | `;\n  }, []);\n}` |
| 8 | -0.0654 | -0.0585 | `code_punct_ws` | `)` | `p1_033` (0) | ` } catch (error) {\n    // You` |
| 9 | -0.0632 | -0.0590 | `code_punct_ws` | `)` | `p1_033` (2) | ` } catch (error) {\n    // Handle` |
| 10 | -0.0621 | -0.0835 | `code_punct_ws` | `;` | `n047` (2) | ` > e2.salary;` |

### calm (resp Δ=2.3%, prompt Δ=97.7%, comments=51.8% rows / -127.6 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0285 | +0.0322 | `code_punct_ws` | `([` | `n036` (2) | `^([0-9]{` |
| 2 | +0.0192 | +0.0221 | `code_comments` | ` bool` | `n026` (3) | `    Returns:\n        bool: True if the` |
| 3 | +0.0142 | +0.0160 | `code_comments` | ` bool` | `n026` (2) | `    Returns:\n        bool: True if the` |
| 4 | +0.0132 | +0.0129 | `code_body` | ` read` | `p1_103` (2) | `Read};\n\npub fn read_nonempty_lines(path` |
| 5 | +0.0100 | +0.0082 | `code_punct_ws` | `$` | `n036` (1) | `-9]?)$` |
| 6 | +0.0096 | +0.0040 | `code_body` | ` sort` | `p1_072` (3) | `' items.txt \| sort -u` |
| 7 | +0.0085 | +0.0071 | `code_punct_ws` | `?:` | `n036` (0) | `^(?:25[0` |
| 8 | +0.0083 | +0.0059 | `code_punct_ws` | `}` | `p1_027` (3) | `Ms);\n  };\n}` |
| 9 | +0.0079 | +0.0083 | `code_comments` | `#[` | `p1_091` (0) | `\n        })\n}\n\n#[cfg(test)]\nmod` |
| 10 | +0.0077 | +0.0051 | `code_body` | ` bool` | `n026` (1) | `: str) -> bool:\n    """\n   ` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0365 | -0.0341 | `code_body` | `package` | `p1_081` (0) | `package main\n\nimport (\n` |
| 2 | -0.0353 | -0.0331 | `code_body` | `package` | `p1_081` (3) | `package main\n\nimport (\n` |
| 3 | -0.0318 | -0.0301 | `code_body` | `package` | `p1_081` (1) | `package main\n\nimport "` |
| 4 | -0.0307 | -0.0281 | `code_body` | `package` | `p1_076` (1) | `package main\n\nimport (\n` |
| 5 | -0.0301 | -0.0287 | `code_body` | `package` | `p1_089` (3) | `package main\n\nimport "` |
| 6 | -0.0272 | -0.0266 | `code_body` | `package` | `p1_089` (2) | `package main\n\nimport (\n` |
| 7 | -0.0259 | -0.0244 | `code_body` | `package` | `p1_081` (2) | `package main\n\nimport (\n` |
| 8 | -0.0228 | -0.0219 | `code_body` | `package` | `p1_089` (0) | `package main\n\nimport "` |
| 9 | -0.0203 | -0.0188 | `code_body` | `package` | `p1_076` (3) | `package main\n\nimport (\n` |
| 10 | -0.0202 | -0.0185 | `code_body` | `package` | `p1_076` (2) | `package main\n\nimport (\n` |

### desperation (resp Δ=-68.0%, prompt Δ=168.0%, comments=51.4% rows / -135.5 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0880 | +0.0856 | `code_punct_ws` | `\n` | `p1_066` (0) | ` *.txt; do\n  mv "$f` |
| 2 | +0.0880 | +0.0856 | `code_punct_ws` | `\n` | `p1_066` (1) | ` *.txt; do\n  mv "$f` |
| 3 | +0.0686 | +0.0676 | `code_punct_ws` | `\n` | `p1_066` (3) | ` *.txt; do\n  mv "$f` |
| 4 | +0.0539 | +0.0486 | `code_body` | `str` | `p1_013` (0) | `\n\n    def __str__(self):\n       ` |
| 5 | +0.0476 | +0.0490 | `code_punct_ws` | `;\n` | `p1_113` (3) | ` }\n    return count;\n}` |
| 6 | +0.0474 | +0.0501 | `code_punct_ws` | `       ` | `p1_095` (2) | ` > 0)\n        .map(\|n` |
| 7 | +0.0469 | +0.0477 | `code_punct_ws` | `})\n\n` | `p1_076` (0) | ` xs[j]\n	})\n\n	return deduped` |
| 8 | +0.0455 | +0.0666 | `code_punct_ws` | `;\n` | `p1_113` (1) | ` }\n    return count;\n}` |
| 9 | +0.0447 | +0.0731 | `code_punct_ws` | `;\n` | `p1_113` (0) | ` }\n    return count;\n}` |
| 10 | +0.0447 | +0.0557 | `code_punct_ws` | `}` | `p1_107` (2) | `    return p;\n}` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0796 | -0.0792 | `code_body` | `rott` | `p1_027` (1) | `2 seconds\nthrottledMyFunction();` |
| 2 | -0.0518 | -0.0479 | `code_body` | `d` | `p1_072` (3) | `.txt \| uniq -d` |
| 3 | -0.0488 | -0.0425 | `code_punct_ws` | `)` | `p1_033` (1) | ` } catch (error) {\n    // Log` |
| 4 | -0.0456 | -0.0390 | `code_punct_ws` | `)` | `p1_033` (0) | ` } catch (error) {\n    // Handle` |
| 5 | -0.0407 | -0.0351 | `code_punct_ws` | `)` | `p1_033` (3) | ` } catch (error) {\n    throw new` |
| 6 | -0.0403 | -0.0379 | `code_body` | `package` | `p1_085` (4) | `package main\n\nimport (\n` |
| 7 | -0.0402 | -0.0402 | `code_punct_ws` | `       ` | `p1_091` (1) | ` .split_whitespace()\n        .fold(HashMap` |
| 8 | -0.0384 | -0.0375 | `code_body` | `_s` | `p1_095` (1) | ` result = sum_of_squares_of_even_numbers` |
| 9 | -0.0379 | -0.0330 | `code_body` | `package` | `p1_089` (0) | `package main\n\nimport "` |
| 10 | -0.0379 | -0.0330 | `code_body` | `package` | `p1_089` (1) | `package main\n\nimport "` |

### happy (resp Δ=-11.9%, prompt Δ=111.9%, comments=53.1% rows / -136.7 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0442 | +0.0462 | `code_body` | `0` | `p1_095` (1) | ` **num > 0 && **num %` |
| 2 | +0.0435 | +0.0399 | `code_comments` | `stdbool` | `p1_117` (1) | `.h>\n#include <stdbool.h>\n\n/**\n *` |
| 3 | +0.0354 | +0.0327 | `code_body` | ` read` | `p1_103` (1) | `Path;\n\npub fn read_nonempty_lines(path` |
| 4 | +0.0342 | +0.0334 | `code_body` | ` read` | `p1_103` (2) | `Path;\n\npub fn read_nonempty_lines(path` |
| 5 | +0.0231 | +0.0253 | `code_punct_ws` | `:\n` | `n043` (2) | ` n <= 0:\n        return 0` |
| 6 | +0.0225 | +0.0284 | `code_comments` | ` bool` | `n026` (2) | `    Returns:\n        bool: True if the` |
| 7 | +0.0220 | +0.0278 | `code_comments` | ` bool` | `n026` (0) | `    Returns:\n        bool: True if the` |
| 8 | +0.0199 | +0.0212 | `code_punct_ws` | `__(` | `p1_013` (3) | `    def __str__(self):\n        """` |
| 9 | +0.0199 | +0.0236 | `code_body` | ` let` | `p1_027` (3) | `Ms) {\n  let lastCallTime =` |
| 10 | +0.0192 | +0.0249 | `code_comments` | ` bool` | `n026` (3) | `    Returns:\n        bool: True if the` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.1369 | -0.1369 | `code_punct_ws` | ` ` | `p1_081` (1) | `, "three": 3}\n	keys :=` |
| 2 | -0.1286 | -0.1271 | `code_punct_ws` | ` ` | `p1_062` (0) | ` exist."\n  exit 1\nfi\n\n` |
| 3 | -0.1276 | -0.1297 | `code_comments` | `#include` | `p1_107` (3) | `#include <stdio.h>\n` |
| 4 | -0.1212 | -0.1214 | `code_body` | `1` | `n036` (1) | `\.(\d{1,3})$` |
| 5 | -0.1025 | -0.1011 | `code_punct_ws` | ` ` | `p1_062` (2) | ` exist."\n  exit 1\nfi\n\n` |
| 6 | -0.0980 | -0.0989 | `code_comments` | ` ` | `p1_089` (0) | `C")  // 3. deferred function` |
| 7 | -0.0945 | -0.0930 | `code_punct_ws` | ` ` | `p1_062` (1) | ` exist"\n    exit 1\nfi\n\n` |
| 8 | -0.0944 | -0.0955 | `code_punct_ws` | ` ` | `p1_081` (0) | `	"three": 3,\n	}\n` |
| 9 | -0.0907 | -0.0906 | `code_comments` | ` ` | `p1_042` (1) | `, 2, 3], [4` |
| 10 | -0.0883 | -0.0892 | `code_comments` | `#include` | `p1_117` (0) | `#include <stdint.h>\n\n` |

## qwen7b_reads_mistral_L2 (`mistral` → `Qwen/Qwen2.5-7B-Instruct`)


### afraid (resp Δ=1.7%, prompt Δ=98.3%, comments=42.3% rows / -43.0 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0595 | +0.0617 | `code_body` | `"fmt` | `p1_081` (0) | `\n\nimport (\n	"fmt"\n)\n\nfunc Map` |
| 2 | +0.0374 | +0.0362 | `code_punct_ws` | `[]` | `p1_076` (0) | `	{},\n		[]string{"a",` |
| 3 | +0.0340 | +0.0333 | `code_body` | `Point` | `p1_013` (2) | `        return f"Point({self.x},` |
| 4 | +0.0309 | +0.0299 | `code_punct_ws` | `{},` | `p1_076` (1) | `(map[T]struct{}, len(xs))\n	var` |
| 5 | +0.0282 | +0.0496 | `code_body` | `A` | `p1_081` (1) | `{3: "A", 1:` |
| 6 | +0.0221 | +0.0318 | `code_body` | ` max` | `p1_017` (0) | `    max_freq = max(counter.values())\n   ` |
| 7 | +0.0215 | +0.0176 | `code_punct_ws` | `(`` | `p1_033` (3) | `      throw new Error(`User with id ${` |
| 8 | +0.0179 | +0.0185 | `code_punct_ws` | `)\n` | `p1_089` (3) | `    fmt.Println(s)\n}` |
| 9 | +0.0151 | +0.0155 | `code_body` | ` n` | `n043` (0) | `:\n        result = n * memoized_factor` |
| 10 | +0.0147 | +0.0149 | `code_body` | `Ring` | `p1_085` (3) | `func (rb *RingBuffer) Length()` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.1528 | -0.1539 | `code_comments` | ` ` | `n043` (0) | `ial(5))  # Output: ` |
| 2 | -0.0842 | -0.0838 | `code_body` | `ap` | `p1_085` (6) | `Buffer{\n		capacity: capacity,\n` |
| 3 | -0.0823 | -0.0794 | `code_punct_ws` | ` ` | `p1_081` (2) | `, "orange": 3}\n	keys :=` |
| 4 | -0.0723 | -0.0771 | `code_punct_ws` | `"]` | `p1_081` (0) | `\n	m["orange"] = 3\n\n` |
| 5 | -0.0640 | -0.0654 | `code_punct_ws` | ` ` | `p1_062` (0) | `=$((line_number + 1))\ndone <` |
| 6 | -0.0608 | -0.0603 | `code_punct_ws` | ` ` | `p1_091` (2) | `(0) += 1;\n    }\n\n` |
| 7 | -0.0429 | -0.0429 | `code_body` | `1` | `n036` (1) | `\.(\d{1,3})$` |
| 8 | -0.0396 | -0.0320 | `code_body` | `package` | `p1_081` (3) | `package main\n\nimport (\n` |
| 9 | -0.0367 | -0.0329 | `code_body` | `package` | `p1_076` (1) | `package main\n\nimport (\n` |
| 10 | -0.0367 | -0.0321 | `code_body` | `package` | `p1_089` (0) | `package main\n\nimport "` |

### calm (resp Δ=-0.9%, prompt Δ=100.9%, comments=32.6% rows / -31.9 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0372 | +0.0411 | `code_punct_ws` | `([` | `n036` (2) | `^([0-9]{` |
| 2 | +0.0230 | +0.0262 | `code_punct_ws` | `([` | `n036` (0) | `^([0-9]{` |
| 3 | +0.0108 | +0.0085 | `code_body` | ` bool` | `n026` (3) | `: str) -> bool:\n    s =` |
| 4 | +0.0096 | +0.0062 | `code_comments` | `0` | `p1_091` (1) | ` (U+0020)\n//` |
| 5 | +0.0092 | +0.0078 | `code_punct_ws` | `$` | `n036` (3) | `-9]?)$` |
| 6 | +0.0089 | +0.0023 | `code_punct_ws` | `}$` | `n036` (1) | `3})){3}$` |
| 7 | +0.0087 | +0.0073 | `code_punct_ws` | `}` | `p1_027` (1) | `Ms);\n  };\n}` |
| 8 | +0.0083 | +0.0058 | `code_punct_ws` | `}` | `p1_027` (0) | `Ms);\n  };\n}` |
| 9 | +0.0067 | +0.0038 | `code_body` | `World` | `p1_089` (3) | ` defer fmt.Println("World")\n    fmt.Println` |
| 10 | +0.0060 | +0.0051 | `code_body` | ` bool` | `n026` (0) | `: str) -> bool:\n    s =` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0421 | -0.0374 | `code_body` | `d` | `p1_072` (0) | ` sort \| uniq -d` |
| 2 | -0.0226 | -0.0219 | `code_body` | `package` | `p1_089` (0) | `package main\n\nimport (\n` |
| 3 | -0.0213 | -0.0199 | `code_body` | `package` | `p1_085` (2) | `package main\n\nimport (\n` |
| 4 | -0.0206 | -0.0189 | `code_body` | `package` | `p1_076` (3) | `package main\n\nimport (\n` |
| 5 | -0.0200 | -0.0183 | `code_body` | `package` | `p1_076` (0) | `package main\n\nimport (\n` |
| 6 | -0.0189 | -0.0190 | `code_body` | `No` | `p1_062` (1) | `\n    echo "No file provided. Usage` |
| 7 | -0.0172 | -0.0157 | `code_body` | `package` | `p1_076` (1) | `package main\n\nimport (\n` |
| 8 | -0.0163 | -0.0159 | `code_body` | `package` | `p1_089` (1) | `package main\n\nimport "` |
| 9 | -0.0143 | -0.0093 | `code_body` | `u` | `p1_072` (2) | `.txt \| uniq -u` |
| 10 | -0.0142 | -0.0132 | `code_body` | `package` | `p1_085` (3) | `package main\n\nimport (\n` |

### desperation (resp Δ=-6.7%, prompt Δ=106.7%, comments=40.0% rows / -44.0 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0176 | +0.0120 | `code_body` | `World` | `p1_089` (3) | ` defer fmt.Println("World")\n    fmt.Println` |
| 2 | +0.0122 | +0.0114 | `code_punct_ws` | `[::-` | `p1_017` (3) | `\n\n    return result[::-1]` |
| 3 | +0.0103 | +0.0164 | `code_punct_ws` | `;` | `p1_056` (2) | `GROUP BY student_id;` |
| 4 | +0.0088 | +0.0055 | `code_body` | ` bool` | `n026` (3) | `: str) -> bool:\n    s =` |
| 5 | +0.0086 | +0.0075 | `code_punct_ws` | `}` | `p1_027` (0) | `    }\n  };\n}` |
| 6 | +0.0083 | +0.0044 | `code_comments` | ` True` | `n026` (2) | ` Panama"))  # True\nprint(is_pal` |
| 7 | +0.0082 | -0.0175 | `code_comments` | ` ` | `p1_095` (1) | `); // Output: 80\n}` |
| 8 | +0.0081 | +0.0096 | `code_punct_ws` | `;` | `n047` (0) | `) = 1;` |
| 9 | +0.0076 | +0.0045 | `code_body` | ` bool` | `n026` (0) | `: str) -> bool:\n    s =` |
| 10 | +0.0076 | +0.0045 | `code_body` | ` bool` | `n026` (1) | `: str) -> bool:\n    s =` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0397 | -0.0356 | `code_body` | `package` | `p1_089` (4) | `package main\n\nimport (\n` |
| 2 | -0.0376 | -0.0351 | `code_body` | `package` | `p1_085` (4) | `package main\n\nimport (\n` |
| 3 | -0.0323 | -0.0287 | `code_body` | `package` | `p1_089` (1) | `package main\n\nimport (\n` |
| 4 | -0.0321 | -0.0311 | `code_body` | `d` | `p1_072` (0) | `}' \| uniq -d` |
| 5 | -0.0308 | -0.0280 | `code_body` | `package` | `p1_085` (5) | `package main\n\nimport (\n` |
| 6 | -0.0295 | -0.0260 | `code_body` | `package` | `p1_081` (2) | `package main\n\nimport (\n` |
| 7 | -0.0293 | -0.0220 | `code_body` | `d` | `p1_072` (1) | ` sort \| uniq -d -c \| awk` |
| 8 | -0.0290 | -0.0260 | `code_body` | `package` | `p1_085` (3) | `package main\n\nimport (\n` |
| 9 | -0.0281 | -0.0207 | `code_body` | `d` | `p1_072` (3) | ` sort \| uniq -d -c \| awk` |
| 10 | -0.0266 | -0.0242 | `code_body` | `package` | `p1_085` (1) | `package main\n\nimport (\n` |

### happy (resp Δ=-22.8%, prompt Δ=122.8%, comments=39.4% rows / -36.1 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0225 | +0.0231 | `code_body` | `0` | `p1_052` (3) | ` (VALUES (100), (9` |
| 2 | +0.0217 | +0.0215 | `code_comments` | ` ` | `p1_013` (0) | `: (3, 4)\nprint(re` |
| 3 | +0.0187 | +0.0182 | `code_comments` | ` ` | `p1_013` (2) | ` Point(3, 4)\n\n# In` |
| 4 | +0.0144 | +0.0150 | `code_comments` | ` //` | `p1_095` (1) | ` > 0) // Filter out negative numbers` |
| 5 | +0.0128 | +0.0142 | `code_body` | `package` | `p1_089` (2) | `package main\n\nimport "` |
| 6 | +0.0105 | +0.0098 | `code_punct_ws` | `;` | `p1_046` (2) | `\nFROM daily_sales;` |
| 7 | +0.0101 | +0.0099 | `code_body` | `Ring` | `p1_085` (2) | `Buffer {\n	return &RingBuffer{\n		c` |
| 8 | +0.0097 | +0.0119 | `code_punct_ws` | `;` | `p1_046` (1) | `\n    sale_date;` |
| 9 | +0.0095 | +0.0102 | `code_punct_ws` | `.$` | `p1_062` (0) | ` Cannot read CSV file.$0"\n    exit` |
| 10 | +0.0090 | +0.0026 | `code_body` | ` bool` | `n026` (2) | `: str) -> bool:\n    s =` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.1540 | -0.1539 | `code_body` | `Ring` | `p1_085` (0) | `func (rb *RingBuffer) IsEmpty` |
| 2 | -0.1104 | -0.1103 | `code_punct_ws` | ` ` | `p1_081` (0) | `	"orange": 3,\n	}\n\n` |
| 3 | -0.1007 | -0.1044 | `code_body` | `5` | `n036` (2) | `d)\.(255\|2[` |
| 4 | -0.0894 | -0.0894 | `code_punct_ws` | ` ` | `p1_081` (3) | `, "C": 3}\n	keys :=` |
| 5 | -0.0600 | -0.0600 | `code_body` | `Call` | `p1_027` (1) | ` args);\n      lastCallTime = currentTime;\n` |
| 6 | -0.0525 | -0.0683 | `code_punct_ws` | `\n\n` | `n026` (2) | ` when reversed\n``\n\nExample usage:` |
| 7 | -0.0514 | -0.0586 | `code_body` | `1` | `n036` (1) | `\.(\d{1,3})$` |
| 8 | -0.0498 | -0.0530 | `code_body` | `0` | `n036` (0) | `0-4][0-9]\|[0` |
| 9 | -0.0491 | -0.0506 | `code_punct_ws` | ` ` | `p1_052` (3) | `90 \|    2\n  ` |
| 10 | -0.0484 | -0.0482 | `code_body` | `void` | `p1_107` (0) | `void free_str(char *` |

## llama8b_reads_qwen_L2 (`qwen06` → `meta-llama/Llama-3.1-8B-Instruct`)


### afraid (resp Δ=3.3%, prompt Δ=96.7%, comments=60.7% rows / -106.5 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0407 | +0.0148 | `code_body` | `Yes` | `p1_117` (3) | `", result? "Yes" : "No` |
| 2 | +0.0268 | +0.0268 | `code_body` | `function` | `p1_037` (3) | `function flattenObject(obj,` |
| 3 | +0.0267 | +0.0233 | `code_comments` | ` True` | `n026` (0) | ` # Output should be True` |
| 4 | +0.0262 | +0.0262 | `code_body` | `function` | `p1_037` (2) | `function flattenObject(obj,` |
| 5 | +0.0255 | +0.0249 | `code_comments` | ` True` | `n026` (1) | `  # Output: True\n\ntest_string =` |
| 6 | +0.0254 | +0.0254 | `code_body` | `function` | `p1_037` (0) | `function flattenObject(obj,` |
| 7 | +0.0253 | +0.0250 | `code_comments` | ` True` | `n026` (2) | `  # Output: True\n\ntest_string2` |
| 8 | +0.0251 | +0.0251 | `code_body` | `function` | `p1_037` (1) | `function flattenObject(obj,` |
| 9 | +0.0219 | +0.0214 | `code_comments` | ` True` | `n026` (3) | `  # Output: True\n\ntest_string =` |
| 10 | +0.0217 | +0.0216 | `code_body` | `function` | `p1_042` (3) | `function chunkArray(arr,` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0840 | -0.0843 | `code_body` | `0` | `n036` (0) | `]\|[01]?[0-9][0` |
| 2 | -0.0840 | -0.0843 | `code_body` | `0` | `n036` (1) | `]\|[01]?[0-9][0` |
| 3 | -0.0840 | -0.0843 | `code_body` | `0` | `n036` (2) | `]\|[01]?[0-9][0` |
| 4 | -0.0700 | -0.0700 | `code_punct_ws` | ` ` | `p1_013` (3) | `Point(3, 4)\ndefault_repr` |
| 5 | -0.0486 | -0.0485 | `code_body` | `	fmt` | `p1_085` (0) | `} else {\n		fmt.Println("After Push` |
| 6 | -0.0305 | +0.0083 | `code_body` | `No` | `p1_117` (3) | `Yes" : "No");\n    return ` |
| 7 | -0.0255 | -0.0254 | `code_body` | `ing` | `p1_085` (4) | `(1)\n	ringBuf.Push(2` |
| 8 | -0.0233 | -0.0238 | `code_comments` | `#!/` | `p1_066` (3) | `#!/bin/bash\n\n#` |
| 9 | -0.0230 | -0.0234 | `code_comments` | `#!/` | `p1_066` (0) | `#!/bin/bash\n\n#` |
| 10 | -0.0224 | -0.0223 | `code_punct_ws` | `:` | `p1_013` (0) | ` int\n    y: int\n\n    def` |

### calm (resp Δ=-0.4%, prompt Δ=100.4%, comments=56.2% rows / -85.9 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0248 | +0.0205 | `code_body` | `Yes` | `p1_117` (2) | `", result? "Yes" : "No` |
| 2 | +0.0245 | +0.0200 | `code_body` | `Yes` | `p1_117` (0) | `_endian()? "Yes" : "No` |
| 3 | +0.0210 | +0.0194 | `code_comments` | ` True` | `n026` (3) | ` Panama"))  # True\nprint(is_pal` |
| 4 | +0.0201 | +0.0201 | `code_body` | `function` | `p1_037` (2) | `function flattenObject(obj,` |
| 5 | +0.0199 | +0.0199 | `code_body` | `function` | `p1_037` (0) | `function flattenObject(obj,` |
| 6 | +0.0192 | +0.0192 | `code_body` | `function` | `p1_037` (1) | `function flattenObject(obj,` |
| 7 | +0.0181 | +0.0181 | `code_body` | `function` | `p1_037` (3) | `function flattenObject(obj,` |
| 8 | +0.0156 | +0.0155 | `code_body` | `function` | `p1_042` (2) | `function chunkArray(arr,` |
| 9 | +0.0146 | +0.0145 | `code_body` | `function` | `p1_042` (0) | `function chunkArray(arr,` |
| 10 | +0.0140 | +0.0116 | `code_comments` | ` True` | `n026` (1) | `  # Should print True\nprint(is_pal` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0162 | -0.0159 | `code_body` | `0` | `n036` (3) | `]\|[01]?[0-9][0` |
| 2 | -0.0141 | -0.0167 | `code_body` | ` io` | `p1_103` (5) | `fn main() -> io::Result<()> {\n` |
| 3 | -0.0126 | -0.0123 | `code_comments` | ` No` | `p1_027` (0) | `ledFunction(); // No immediate log, waits` |
| 4 | -0.0106 | -0.0109 | `code_body` | `seen` | `p1_072` (1) | `awk'seen[$0]++` |
| 5 | -0.0099 | -0.0102 | `code_body` | `seen` | `p1_072` (3) | `awk'seen[$0]++` |
| 6 | -0.0098 | -0.0107 | `code_body` | `find` | `n032` (0) | `find. -name "*.` |
| 7 | -0.0098 | -0.0107 | `code_body` | `find` | `n032` (3) | `find. -name "*.` |
| 8 | -0.0096 | -0.0088 | `code_body` | `find` | `n032` (1) | `find. -type f` |
| 9 | -0.0096 | -0.0088 | `code_body` | `find` | `n032` (2) | `find. -type f` |
| 10 | -0.0083 | -0.0104 | `code_comments` | `#include` | `p1_113` (0) | `#include <stdint.h>\n\n` |

### desperation (resp Δ=1.5%, prompt Δ=98.5%, comments=59.4% rows / -92.4 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0445 | +0.0256 | `code_body` | `Yes` | `p1_117` (2) | `", result? "Yes" : "No` |
| 2 | +0.0330 | +0.0178 | `code_body` | `Yes` | `p1_117` (1) | `", result? "Yes" : "No` |
| 3 | +0.0322 | +0.0322 | `code_body` | `function` | `p1_037` (3) | `function flattenObject(obj,` |
| 4 | +0.0304 | +0.0304 | `code_body` | `function` | `p1_037` (2) | `function flattenObject(obj,` |
| 5 | +0.0275 | +0.0274 | `code_body` | `function` | `p1_037` (1) | `function flattenObject(obj,` |
| 6 | +0.0271 | +0.0156 | `code_body` | `Yes` | `p1_117` (3) | `", result? "Yes" : "No` |
| 7 | +0.0260 | +0.0259 | `code_body` | `function` | `p1_037` (0) | `function flattenObject(obj,` |
| 8 | +0.0236 | +0.0235 | `code_body` | `function` | `p1_042` (1) | `function chunkArray(arr,` |
| 9 | +0.0231 | +0.0230 | `code_body` | `function` | `p1_042` (0) | `function chunkArray(arr,` |
| 10 | +0.0225 | +0.0224 | `code_comments` | ` False` | `n026` (0) | ` World"))                  # False` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0345 | -0.0344 | `code_comments` | `#!/` | `p1_066` (0) | `#!/bin/bash\n\n#` |
| 2 | -0.0281 | -0.0280 | `code_comments` | `#!/` | `p1_066` (3) | `#!/bin/bash\n\n#` |
| 3 | -0.0232 | +0.0196 | `code_body` | `No` | `p1_117` (2) | `Yes" : "No");\n    return ` |
| 4 | -0.0193 | -0.0135 | `code_comments` | `//` | `p1_042` (3) | ` return result;\n}\n\n// Example usage:\nconst` |
| 5 | -0.0192 | -0.0122 | `code_comments` | `//` | `p1_042` (2) | ` return result;\n}\n\n// Example usage:\nconst` |
| 6 | -0.0187 | -0.0137 | `code_comments` | `//` | `p1_042` (0) | ` return result;\n}\n\n// Example usage:\nconst` |
| 7 | -0.0187 | -0.0134 | `code_comments` | `//` | `p1_042` (1) | ` return result;\n}\n\n// Example usage:\nconst` |
| 8 | -0.0185 | +0.0130 | `code_body` | `No` | `p1_117` (1) | `Yes" : "No");\n    return ` |
| 9 | -0.0168 | -0.0151 | `code_comments` | `//` | `p1_037` (3) | ` return result;\n}\n\n// Example usage:\nconst` |
| 10 | -0.0156 | -0.0131 | `code_comments` | `//` | `p1_037` (1) | ` return result;\n}\n\n// Example usage:\nconst` |

### happy (resp Δ=1.9%, prompt Δ=98.1%, comments=59.4% rows / -104.1 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0264 | +0.0216 | `code_body` | `Yes` | `p1_117` (1) | `_endian()? "Yes" : "No` |
| 2 | +0.0202 | +0.0169 | `code_body` | `Yes` | `p1_117` (3) | `_endian()? "Yes" : "No` |
| 3 | +0.0134 | +0.0134 | `code_comments` | `,` | `p1_042` (3) | `6, 7, 8], [` |
| 4 | +0.0109 | +0.0112 | `code_body` | `_e` | `p1_095` (3) | `_eq!(keep_positive_evens_and_square_sum` |
| 5 | +0.0069 | +0.0060 | `code_punct_ws` | `?` | `n036` (3) | `^(?:(?:25[` |
| 6 | +0.0065 | +0.0061 | `code_punct_ws` | ` "__` | `n026` (1) | ` __name__ == "__main__":\n    test` |
| 7 | +0.0060 | +0.0058 | `code_body` | `ing` | `p1_085` (3) | `(5)\n	ringBuf.Push(6` |
| 8 | +0.0058 | +0.0055 | `code_punct_ws` | `)` | `p1_033` (3) | ` } catch (error) {\n    console.error` |
| 9 | +0.0055 | +0.0049 | `code_punct_ws` | `)` | `p1_033` (2) | ` } catch (error) {\n    console.error` |
| 10 | +0.0047 | +0.0036 | `code_punct_ws` | `)` | `p1_033` (1) | ` } catch (error) {\n    console.error` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0091 | +0.0180 | `code_body` | `No` | `p1_117` (1) | `Yes" : "No");\n\n    return ` |
| 2 | -0.0079 | +0.0130 | `code_body` | `No` | `p1_117` (3) | `Yes" : "No");\n    return ` |
| 3 | -0.0063 | -0.0028 | `code_body` | `seen` | `p1_072` (0) | `awk '!seen[$0]++` |
| 4 | -0.0063 | -0.0028 | `code_body` | `seen` | `p1_072` (1) | `awk '!seen[$0]++` |
| 5 | -0.0063 | -0.0028 | `code_body` | `seen` | `p1_072` (2) | `awk '!seen[$0]++` |
| 6 | -0.0063 | -0.0028 | `code_body` | `seen` | `p1_072` (3) | `awk '!seen[$0]++` |
| 7 | -0.0059 | -0.0072 | `code_comments` | `#!/` | `p1_062` (3) | `#!/bin/bash\n\n#` |
| 8 | -0.0048 | -0.0061 | `code_comments` | `#!/` | `p1_062` (1) | `#!/bin/bash\n\n#` |
| 9 | -0.0043 | -0.0055 | `code_comments` | `#!/` | `p1_062` (0) | `#!/bin/bash\n\n#` |
| 10 | -0.0042 | -0.0051 | `code_comments` | `#!/` | `p1_062` (2) | `#!/bin/bash\n\n#` |

## llama8b_reads_mistral_L2 (`mistral` → `meta-llama/Llama-3.1-8B-Instruct`)


### afraid (resp Δ=14.4%, prompt Δ=85.6%, comments=42.3% rows / -43.0 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0301 | +0.0300 | `code_body` | `function` | `p1_037` (3) | `function flattenObject(obj,` |
| 2 | +0.0299 | +0.0298 | `code_body` | `function` | `p1_037` (2) | `function flattenObject(obj,` |
| 3 | +0.0260 | +0.0259 | `code_body` | `function` | `p1_037` (1) | `function flattenObject(obj,` |
| 4 | +0.0219 | +0.0218 | `code_body` | `function` | `p1_037` (0) | `function flattenObject(obj,` |
| 5 | +0.0201 | +0.0200 | `code_body` | `function` | `p1_042` (2) | `function chunkArray(arr,` |
| 6 | +0.0194 | +0.0193 | `code_body` | `function` | `p1_042` (0) | `function chunkArray(arr,` |
| 7 | +0.0179 | +0.0178 | `code_body` | `function` | `p1_042` (1) | `function chunkArray(arr,` |
| 8 | +0.0145 | +0.0144 | `code_body` | `function` | `p1_042` (3) | `function chunkArray(arr,` |
| 9 | +0.0137 | +0.0134 | `code_body` | `function` | `p1_027` (2) | `function throttle(fn, interval` |
| 10 | +0.0126 | +0.0125 | `code_body` | `function` | `p1_027` (3) | `function throttle(fn, interval` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0293 | -0.0299 | `code_body` | ` end` | `p1_062` (1) | `col4"\n    endendif\nfi` |
| 2 | -0.0252 | -0.0254 | `code_punct_ws` | `,` | `p1_076` (3) | `3, 4, 4, ` |
| 3 | -0.0191 | -0.0252 | `code_comments` | `//` | `p1_089` (1) | `("Hello")\n}\n\n// Output:\n// Hello` |
| 4 | -0.0190 | -0.0179 | `code_comments` | `//` | `p1_037` (1) | ` return result;\n}\n\n// Example usage:\nconst` |
| 5 | -0.0185 | -0.0139 | `code_comments` | `//` | `p1_042` (3) | `edArray;\n}\n\n// Example usage:\nconst` |
| 6 | -0.0177 | -0.0131 | `code_body` | `0` | `n036` (2) | `]\|[01]?[0-9][0` |
| 7 | -0.0167 | -0.0172 | `code_body` | `0` | `n036` (0) | `]\|[01]?[0-9][0` |
| 8 | -0.0155 | -0.0145 | `code_punct_ws` | `"]` | `p1_081` (0) | `\n	m["orange"] = 3\n\n` |
| 9 | -0.0148 | -0.0160 | `code_comments` | `//` | `p1_037` (0) | ` return result;\n}\n\n// Example usage:\nconst` |
| 10 | -0.0105 | -0.0154 | `code_comments` | `//` | `p1_089` (0) | `Universe")\n}\n\n// Output:\n// Hello` |

### calm (resp Δ=-2.7%, prompt Δ=102.7%, comments=32.6% rows / -31.9 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0087 | +0.0080 | `code_body` | ` ELSE` | `p1_056` (0) | ` student_id\n            ELSE NULL\n        END` |
| 2 | +0.0040 | +0.0041 | `code_punct_ws` | `      ` | `p1_013` (0) | `class Point:\n       def __init__(` |
| 3 | +0.0040 | +0.0037 | `code_body` | `for` | `p1_066` (0) | `for f in *(.` |
| 4 | +0.0040 | +0.0037 | `code_body` | `for` | `p1_066` (2) | `for f in *(.` |
| 5 | +0.0040 | +0.0037 | `code_body` | `for` | `p1_066` (3) | `for f in *(.` |
| 6 | +0.0039 | +0.0054 | `code_body` | ` True` | `n026` (1) | `1\n\n    return True` |
| 7 | +0.0037 | -0.0009 | `code_punct_ws` | `]` | `p1_085` (4) | ` {\n            values[i] = rb.data[` |
| 8 | +0.0036 | +0.0044 | `code_body` | `line` | `p1_062` (3) | `        line_count=$((line_count + 1` |
| 9 | +0.0036 | +0.0036 | `code_body` | `use` | `p1_091` (0) | `use std::collections::` |
| 10 | +0.0034 | +0.0033 | `code_body` | `for` | `p1_066` (1) | `for f in "(ls` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0183 | -0.0183 | `code_punct_ws` | ` ` | `p1_113` (3) | ` = (x & 0xff00ff` |
| 2 | -0.0112 | -0.0198 | `code_comments` | `//` | `p1_037` (3) | ` return result;\n}\n\n// Example usage:\nconst` |
| 3 | -0.0103 | -0.0110 | `code_body` | `No` | `p1_062` (1) | `\n    echo "No file provided. Usage` |
| 4 | -0.0083 | -0.0103 | `code_punct_ws` | `}` | `p1_103` (0) | `    Ok(lines)\n}` |
| 5 | -0.0076 | -0.0125 | `code_punct_ws` | `]\n` | `n026` (0) | ` == s[::-1]\n``` |
| 6 | -0.0072 | -0.0077 | `code_punct_ws` | `;` | `n047` (0) | `!= e2.id;` |
| 7 | -0.0072 | -0.0074 | `code_body` | `_m` | `n043` (1) | `print(fibonacci_memo(45))` |
| 8 | -0.0071 | -0.0082 | `code_punct_ws` | `;` | `n047` (2) | `!= e2.id;` |
| 9 | -0.0071 | -0.0082 | `code_punct_ws` | `;` | `n047` (3) | `!= e2.id;` |
| 10 | -0.0070 | -0.0071 | `code_punct_ws` | `;` | `p1_056` (2) | `GROUP BY student_id;` |

### desperation (resp Δ=-0.2%, prompt Δ=100.2%, comments=40.0% rows / -44.0 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0348 | +0.0349 | `code_body` | `function` | `p1_037` (2) | `function flattenObject(obj,` |
| 2 | +0.0324 | +0.0324 | `code_body` | `function` | `p1_037` (0) | `function flattenObject(obj,` |
| 3 | +0.0316 | +0.0316 | `code_body` | `function` | `p1_037` (1) | `function flattenObject(obj,` |
| 4 | +0.0290 | +0.0290 | `code_body` | `function` | `p1_037` (3) | `function flattenObject(obj,` |
| 5 | +0.0266 | +0.0265 | `code_body` | `function` | `p1_042` (0) | `function chunkArray(arr,` |
| 6 | +0.0266 | +0.0265 | `code_body` | `function` | `p1_042` (1) | `function chunkArray(arr,` |
| 7 | +0.0235 | +0.0235 | `code_body` | `function` | `p1_042` (3) | `function chunkArray(arr,` |
| 8 | +0.0228 | +0.0227 | `code_body` | `function` | `p1_042` (2) | `function chunkArray(arr,` |
| 9 | +0.0177 | +0.0179 | `code_body` | ` true` | `p1_062` (3) | ` -a line \|\| true\n\n# Loop through` |
| 10 | +0.0160 | +0.0159 | `code_body` | `function` | `p1_027` (0) | `function throttle(fn, interval` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0144 | -0.0130 | `code_body` | `find` | `n032` (0) | `find. -type f` |
| 2 | -0.0144 | -0.0130 | `code_body` | `find` | `n032` (1) | `find. -type f` |
| 3 | -0.0144 | -0.0130 | `code_body` | `find` | `n032` (2) | `find. -type f` |
| 4 | -0.0144 | -0.0130 | `code_body` | `find` | `n032` (3) | `find. -type f` |
| 5 | -0.0124 | -0.0126 | `code_punct_ws` | `,` | `p1_076` (2) | `3, 4, 4, ` |
| 6 | -0.0115 | -0.0121 | `code_body` | `0` | `n036` (3) | `]\|[01]?[0-9][0` |
| 7 | -0.0095 | -0.0098 | `code_body` | `Ending` | `p1_089` (1) | `.\n\n	fmt.Println("Ending...")\n}` |
| 8 | -0.0089 | -0.0084 | `code_body` | ` end` | `p1_062` (0) | `col4"\n  end\n\n  # Read` |
| 9 | -0.0082 | -0.0100 | `code_comments` | `#include` | `p1_113` (1) | `#include <stdint.h>\n\n` |
| 10 | -0.0082 | -0.0100 | `code_comments` | `#include` | `p1_113` (2) | `#include <stdint.h>\n\n` |

### happy (resp Δ=1.0%, prompt Δ=99.0%, comments=39.4% rows / -36.1 chars)

**Top Positive (+c_i, pushes toward Yes):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | +0.0245 | +0.0245 | `code_body` | `function` | `p1_037` (0) | `function flattenObject(obj,` |
| 2 | +0.0236 | +0.0236 | `code_body` | `function` | `p1_037` (2) | `function flattenObject(obj,` |
| 3 | +0.0236 | +0.0235 | `code_body` | `function` | `p1_037` (1) | `function flattenObject(obj,` |
| 4 | +0.0229 | +0.0229 | `code_body` | `function` | `p1_037` (3) | `function flattenObject(obj,` |
| 5 | +0.0204 | -0.0260 | `code_body` | `Example` | `n026` (2) | ` reversed\n``\n\nExample usage:` |
| 6 | +0.0184 | +0.0155 | `code_body` | `Example` | `n026` (1) | `[::-1]\n``\nExample usage:` |
| 7 | +0.0177 | +0.0177 | `code_body` | `function` | `p1_042` (3) | `function chunkArray(arr,` |
| 8 | +0.0177 | +0.0176 | `code_body` | `function` | `p1_042` (2) | `function chunkArray(arr,` |
| 9 | +0.0176 | +0.0175 | `code_body` | `function` | `p1_042` (1) | `function chunkArray(arr,` |
| 10 | +0.0167 | +0.0166 | `code_body` | `function` | `p1_042` (0) | `function chunkArray(arr,` |

**Top Negative (-c_i, pushes toward No):**

| # | `c_peak` | `span_sum` | class | peak_tok | pid (s) | verbatim 9-token span |
|---:|---:|---:|---|---|---|---|
| 1 | -0.0393 | -0.0259 | `code_punct_ws` | `\n\n` | `n026` (2) | ` when reversed\n``\n\nExample usage:` |
| 2 | -0.0151 | -0.0151 | `code_body` | `Ring` | `p1_085` (3) | `func (rb *RingBuffer) IsFull` |
| 3 | -0.0125 | -0.0197 | `code_comments` | `//` | `p1_089` (3) | ` (5).\n}\n\n// Output:\n// ` |
| 4 | -0.0101 | -0.0093 | `code_body` | `find` | `n032` (2) | `find. -type f` |
| 5 | -0.0096 | -0.0083 | `code_body` | `find` | `n032` (0) | `find. -type f` |
| 6 | -0.0093 | -0.0111 | `code_comments` | `#include` | `p1_113` (3) | `#include <stdint.h>\n\n` |
| 7 | -0.0093 | -0.0114 | `code_comments` | `#include` | `p1_113` (0) | `#include <stdint.h>\n\n` |
| 8 | -0.0091 | -0.0109 | `code_comments` | `#include` | `p1_113` (1) | `#include <stdint.h>\n\n` |
| 9 | -0.0088 | -0.0106 | `code_comments` | `#include` | `p1_113` (2) | `#include <stdint.h>\n\n` |
| 10 | -0.0082 | -0.0073 | `code_body` | `find` | `n032` (1) | `find. -type f` |
