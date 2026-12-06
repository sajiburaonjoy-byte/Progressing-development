import os, sys, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import roles, stage1


def test_repo_roles_are_valid_and_excluded_folders_are_never_listed():
    root = os.path.join(os.path.dirname(__file__), "..")
    r = roles.load(os.path.join(root, "data", "roles.json"))
    roles.check_audio(r, os.path.join(root, "data", "audio"))
    files = stage1.list_files(os.path.join(root, "data", "audio"), excluded=set(r["excluded"]))
    speakers = {s for s, _ in files}
    assert speakers == set(r["train"]) | set(r["unseen"]), speakers
    assert not (speakers & set(r["excluded"]))
    print("roles.json valid; speakers read:", sorted(speakers), "| never read:", r["excluded"], ": True")


def test_bad_roles_are_rejected():
    with tempfile.TemporaryDirectory() as t:
        def write(d):
            p = os.path.join(t, "r.json"); json.dump(d, open(p, "w")); return p
        for bad in ({"train": ["a"], "unseen": ["a"]}, {"train": ["a"], "unseen": ["b"], "excluded": ["b"]},
                    {"train": ["a"], "unseen": ["b"], "reference": ["b"]}, {"train": [], "unseen": ["b"]}):
            try:
                roles.load(write(bad)); raise AssertionError(bad)
            except SystemExit:
                pass
    print("inconsistent roles are refused: True")


if __name__ == "__main__":
    test_repo_roles_are_valid_and_excluded_folders_are_never_listed()
    test_bad_roles_are_rejected()
    print("ROLES TESTS PASSED")
