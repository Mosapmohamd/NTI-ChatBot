from app.catalog.qualifications import QUALIFICATION_RANK


def test_qualification_rank_matches_the_plan():
    assert QUALIFICATION_RANK == {
        "secondary": 1,
        "technical_diploma": 2,
        "undergraduate": 3,
        "bachelor": 4,
        "master": 5,
        "phd": 6,
    }


def test_ranks_are_distinct_and_increasing():
    ranks = list(QUALIFICATION_RANK.values())

    assert len(set(ranks)) == len(ranks)
    assert ranks == sorted(ranks)  # the order of the keys is the order of the qualifications
    assert ranks == list(range(1, len(ranks) + 1))


def test_field_codes_are_the_six_codes():
    from app.catalog.qualifications import FIELD_CODES

    assert FIELD_CODES == (
        "engineering",
        "computer_science",
        "science",
        "commerce",
        "arts_humanities",
        "other",
    )
