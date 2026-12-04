# Property: prefix-cache block isolation (illustrative)

For every reachable state of an abstract single-worker prefix cache with
reference-counted blocks: a block shared by two requests holds identical token
prefixes, and a freed block is never read before it is reallocated.
