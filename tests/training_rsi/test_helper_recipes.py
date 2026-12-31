from .test_native import call as call
from .test_runtime import rt as rt


def test_module_recipes_are_part_of_staging_and_one_read_only_lookup(call, rt):
    modules = ["parameter_identity", "batch_identity", "observations"]
    hints = call("research", "helpers", modules=modules)
    assert not rt.store.heads("main")
    assert hints["measurement/observations.py"].startswith("emit(kind, **fields)")
    assert "observations.emit(**ev)" in hints["measurement/batch_identity.py"]
    assert "common_tiles" in hints["measurement/parameter_identity.py"]
    staged = call("research", "stage", modules=modules, directory="search")
    for name in modules[:2]:
        assert staged["quick_start"][name + ".py"] == hints["measurement/" + name + ".py"]
    assert len(staged["artifacts"]) == 3


def test_no_ambiguous_or_external_batch_lookup(call):
    call("research", "helpers", modules=[], error="nonempty")
    call("research", "helpers", modules=["../evaluate.py"], error="relative module")
    call("research", "helpers", module="observations", modules=["observations"], error="either")
