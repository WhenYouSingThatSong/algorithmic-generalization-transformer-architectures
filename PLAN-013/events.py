"""Write-site and read-site interventions on the historical ADD mod-23 DAG.

The functions run on CPU and use only graph structure or raw problem inputs.
An event is a graph, a round and a *producer definition* position. Two children
reading the same producer in one round share one event.
"""

import torch


MODULUS = 23


def read_candidates(info: torch.Tensor, child_depth: int) -> torch.Tensor:
    """Select every producer needed by a definition first computed at child_depth.

    Column zero is the definition depth (-1 on other tokens). Odd columns
    encode operand pointers, even columns after zero encode operator IDs.
    Leaves (depth zero) only read immutable literal inputs.
    """
    if child_depth < 0:
        raise ValueError("child depth must be nonnegative")
    depths = info[..., 0]
    mask = torch.zeros_like(depths, dtype=torch.bool)
    if child_depth == 0:
        return mask
    child_rows, children = torch.where(depths == child_depth)
    operands = info[child_rows, children, 1::2]
    uses, columns = torch.where(operands >= 0)
    rows, producers = child_rows[uses], operands[uses, columns].long()
    if torch.any(producers >= depths.shape[1]):
        raise ValueError("operand position is outside the example")
    parent_depths = depths[rows, producers]
    if torch.any((parent_depths < 0) | (parent_depths >= child_depth)):
        raise ValueError("an internal ADD must read an earlier producer definition")
    mask[rows, producers] = True
    return mask


def site_candidates(info: torch.Tensor, boundary: int, site: str) -> torch.Tensor:
    """Boundary d is before pass d+1, the first supervised write of depth d."""
    if site == "read":
        return read_candidates(info, boundary)
    if site == "write" and boundary >= 0:
        return info[..., 0] == boundary
    raise ValueError("expected read/write site and a nonnegative boundary")


def donor_rounds(site: str, boundary: int) -> int:
    """Earliest source round having written the slot, at least the recipient age.

    A write-site slot is unpopulated on the reference input to the next pass:
    advance the counterfactual *donor* one more pass to obtain a result-bearing
    representation. Read-site parents are already available at this boundary.
    """
    if boundary < 0 or site not in ("read", "write"):
        raise ValueError("expected read/write site and a nonnegative boundary")
    return boundary + (site == "write")


def draw_batch_gate(generator: torch.Generator, batch_prob: float = 0.05) -> bool:
    if not 0 <= batch_prob <= 1:
        raise ValueError("batch probability must be in [0, 1]")
    return bool(torch.rand((), generator=generator) < batch_prob)


def sample_mask(candidates: torch.Tensor, generator: torch.Generator,
                token_prob: float = 0.5) -> torch.Tensor:
    if not 0 <= token_prob <= 1:
        raise ValueError("token probability must be in [0, 1]")
    return candidates & (torch.rand(candidates.shape, generator=generator) < token_prob)


def _leaf_coefficients(graph, position, cache):
    """Coefficient of each input literal in this result (all arithmetic mod 23)."""
    if position in cache:
        return cache[position]
    depth, *expression = graph[position]
    operands = [p for p in expression[::2] if p >= 0]
    operators = [op for op in expression[1::2] if op >= 0]
    if not operands or any(p >= len(graph) for p in operands):
        raise ValueError("missing or invalid ADD operands")
    if depth == 0 and len(operands) == 1 and graph[operands[0]][0] < 0 and not operators:
        result = {operands[0]: 1}
    else:
        if depth <= 0 or operators != [0] * (len(operands) - 1):
            raise ValueError("expected a mod-23 ADD definition")
        result = {}
        for p in operands:
            if not 0 <= graph[p][0] < depth:
                raise ValueError("ADD parent must be a strictly earlier definition")
            for literal, weight in _leaf_coefficients(graph, p, cache).items():
                result[literal] = (result.get(literal, 0) + weight) % MODULUS
    cache[position] = result
    return result


def counterfactual_edits(info: torch.Tensor, mask: torch.Tensor, offsets: torch.Tensor):
    """Return rows, producers, request indices, literal positions, and leaf shifts.

    Offsets are required to be 1..22, in mask.nonzero() row-major order. For
    each requested producer choose one literal with a nonzero coefficient and
    shift it by offset / coefficient mod 23. When all coefficients cancel the
    requested producer cannot change under a leaf edit: omit it in *both* B/D.
    """
    rows, producers = torch.where(mask)
    if offsets.ndim != 1 or offsets.numel() != rows.numel():
        raise ValueError("expected one offset per selected position")
    if offsets.is_floating_point() or torch.any((offsets <= 0) | (offsets >= MODULUS)):
        raise ValueError("semantic offsets must be integers in 1..22")
    kept, literals, shifts = [], [], []
    previous_row = -1
    for i, (b, pos, offset) in enumerate(zip(rows.tolist(), producers.tolist(), offsets.tolist())):
        if b != previous_row:
            graph, cache = info[b].tolist(), {}
            previous_row = b
        coeffs = _leaf_coefficients(graph, pos, cache)
        for literal, weight in sorted(coeffs.items()):
            if weight:
                kept.append(i)
                literals.append(literal)
                shifts.append(offset * pow(weight, -1, MODULUS) % MODULUS)
                break
    kept = torch.tensor(kept, dtype=torch.long)
    return (rows[kept], producers[kept], kept, torch.tensor(literals, dtype=torch.long),
            torch.tensor(shifts, dtype=torch.long))


def counterfactual_sources(x: torch.Tensor, info: torch.Tensor, mask: torch.Tensor,
                           offsets: torch.Tensor):
    """Build one independent same-topology source input per feasible request.

    Return (donor_inputs, rows, positions, kept_request_indices). Callers
    apply donor_rounds(site, boundary), then transplant only the source's
    detached hidden vector at that position.
    """
    rows, positions, kept, literals, shifts = counterfactual_edits(info, mask, offsets)
    donor_inputs = x.index_select(0, rows)
    index = torch.arange(rows.numel())
    before = donor_inputs[index, literals, 3]
    if torch.any((before < 0) | (before >= MODULUS)):
        raise ValueError("expected an immutable numeric literal at the donor edit")
    donor_inputs[index, literals, 3] = (before + shifts) % MODULUS
    return donor_inputs, rows, positions, kept
