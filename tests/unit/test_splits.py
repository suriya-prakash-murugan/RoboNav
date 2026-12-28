from robonav.evaluation.splits import load_split


def test_split_sizes():
    assert len(load_split("validation")) == 100
    assert len(load_split("test")) == 200


def test_rooms_are_the_same_every_time():
    assert load_split("validation") == load_split("validation")


def test_no_room_is_in_both_splits():
    assert not set(load_split("validation")) & set(load_split("test"))