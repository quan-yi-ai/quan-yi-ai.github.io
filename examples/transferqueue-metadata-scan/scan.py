import json
import sys
import time

ROWS = 4096
BATCH = 32


def scan(state, span, shift, queries):
    total = 0
    for q in range(queries):
        i = ((q * 2243 + 17) & (ROWS - 1)) << shift
        found = 0
        while found < BATCH:
            if state[i] == 1:
                total += i >> shift
                found += 1
            i = (i + 1) & (span - 1)
    return total


if __name__ == "__main__":
    shift, queries = map(int, sys.argv[1:])
    span = ROWS << shift
    state = bytearray(span)
    for row in range(ROWS):
        state[row << shift] = 1 if row % 5 else 2
    scan(state, span, shift, 256)
    start = time.perf_counter_ns()
    checksum = scan(state, span, shift, queries)
    print(json.dumps({"ns": time.perf_counter_ns() - start, "checksum": checksum}))
