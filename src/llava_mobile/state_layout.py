"""Extract hash-bound KV spans for the pinned LLaVA PTE layout.

This deliberately rejects unknown mutable state, views, dynamic layouts and
other dtypes. It is not a generic state serializer for arbitrary models.
"""
from pathlib import Path
import hashlib
import math
import os


def layout_from_plan(plan, hidden_size, context_length):
    ranges=[]
    expected_bytes=2*hidden_size*context_length*4
    raw_sizes=list(plan.non_const_buffer_sizes)
    if len(raw_sizes)<2 or raw_sizes[0]!=0:raise ValueError("invalid_reserved_buffer")
    # PTE reserves memory_id=0. MethodMeta / HierarchicalAllocator expose
    # buffers starting at index zero, so translate both sizes and region IDs.
    sizes=raw_sizes[1:]
    if len(sizes)>64 or any(type(n) is not int or n<0 for n in sizes) or sum(sizes)>1024**3:
        raise ValueError("invalid_planned_memory")
    for item in plan.values:
        tensor=item.val
        allocation=getattr(tensor,"allocation_info",None)
        if allocation is None or not getattr(tensor,"data_buffer_idx",0):continue
        shape=tensor.sizes
        if (int(tensor.scalar_type)!=6 or tensor.storage_offset!=0 or int(tensor.shape_dynamism)!=0
            or tensor.extra_tensor_info is not None or tensor.dim_order!=[0,1,2,3]
            or len(shape)!=4 or shape[0]!=1 or shape[2]!=context_length
            or any(type(n) is not int or n<1 for n in shape) or shape[1]*shape[3]!=hidden_size):
            raise ValueError("unsupported_mutable_tensor")
        offset=allocation.memory_offset_low | (allocation.memory_offset_high << 32)
        length=math.prod(shape)*4; buffer_id=allocation.memory_id-1
        if not 0<=buffer_id<len(sizes) or offset<0 or offset+length>sizes[buffer_id]:
            raise ValueError("state_region_out_of_bounds")
        ranges.append([buffer_id,offset,length])
    ranges.sort()
    if len(ranges)!=2 or sum(r[2] for r in ranges)!=expected_bytes:
        raise ValueError("expected_exactly_two_kv_tensors")
    for first,second in zip(ranges,ranges[1:]):
        if first[0]==second[0] and first[1]+first[2]>second[1]:raise ValueError("overlapping_state_regions")
    return {"schema":1,"regions":ranges,"bytes":expected_bytes,"planned_sizes":sizes,
        "hidden_size":hidden_size,"context_length":context_length}


def inspect_kv_layout(path: Path, hidden_size: int, context_length: int):
    from executorch.exir._serialize._program import _get_extended_header, _flatbuffer_to_program
    os.environ.setdefault("FLATC_EXECUTABLE",str(Path(__file__).resolve().parents[2]/".venv/Scripts/flatc.exe"))
    with path.open("rb") as stream:
        header=_get_extended_header(stream.read(128))
        if header is None or not header.is_valid() or not 8<=header.program_size<=16*1024**2:
            raise ValueError("unsupported_pte_header")
        stream.seek(0);data=stream.read(header.program_size)
        if len(data)!=header.program_size:raise ValueError("truncated_program")
    program=_flatbuffer_to_program(data)
    plans=[p for p in program.execution_plan if p.name=="forward"]
    if len(plans)!=1:raise ValueError("invalid_forward_plan")
    return {**layout_from_plan(plans[0],hidden_size,context_length),
        "program_header_sha256":hashlib.sha256(data).hexdigest(),"program_bytes":len(data)}
