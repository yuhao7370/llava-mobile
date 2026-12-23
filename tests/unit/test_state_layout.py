from types import SimpleNamespace as S
import pytest
from llava_mobile.state_layout import layout_from_plan


def tensor(offset, **overrides):
    value=dict(allocation_info=S(memory_id=1,memory_offset_low=offset,memory_offset_high=0),
        data_buffer_idx=1,scalar_type=6,storage_offset=0,shape_dynamism=0,extra_tensor_info=None,
        dim_order=[0,1,2,3],sizes=[1,2,8,4])
    value.update(overrides)
    return S(val=S(**value))


def test_only_initialized_kv_is_persisted_not_constants_or_scratch():
    plan=S(non_const_buffer_sizes=[0,2048],values=[tensor(128),tensor(512),tensor(0,data_buffer_idx=0),tensor(0,allocation_info=None)])
    result=layout_from_plan(plan,8,8)
    assert result['regions']==[[0,128,256],[0,512,256]]
    assert result['planned_sizes']==[2048]
    assert result['bytes']==512


@pytest.mark.parametrize('change',[{'scalar_type':5},{'storage_offset':1},{'shape_dynamism':1},
    {'extra_tensor_info':S(location=1)},{'sizes':[1,2,16,4]},{'dim_order':[0,2,1,3]}])
def test_unknown_state_format_is_rejected(change):
    with pytest.raises(ValueError,match='unsupported_mutable_tensor'):
        layout_from_plan(S(non_const_buffer_sizes=[0,2048],values=[tensor(128,**change),tensor(512)]),8,8)


def test_overlap_and_out_of_bounds_are_rejected():
    with pytest.raises(ValueError,match='overlapping'):
        layout_from_plan(S(non_const_buffer_sizes=[0,2048],values=[tensor(128),tensor(256)]),8,8)
    with pytest.raises(ValueError,match='out_of_bounds'):
        layout_from_plan(S(non_const_buffer_sizes=[0,2048],values=[tensor(128),tensor(2040)]),8,8)


def test_missing_kv_fails_instead_of_silently_losing_history():
    with pytest.raises(ValueError,match='exactly_two'):
        layout_from_plan(S(non_const_buffer_sizes=[0,2048],values=[tensor(128)]),8,8)
