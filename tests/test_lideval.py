from lideval.benchmarks import view
from lideval.labels import Label, Matcher, parse
from lideval.score import score, shared


def L(code):
    return parse(code)


def test_parse_formats():
    assert parse("__label__eng_Latn") == Label("eng", "Latn")
    assert parse("fa") == Label("fas")  # ISO 639-1
    assert parse("per") == Label("fas")  # ISO 639-2B
    assert parse("zh-Hant") == Label("zho", "Hant")  # BCP-47
    assert parse("zh-Hant-TW") == Label("zho", "Hant")
    assert parse("cat_Latn_vale1252") == Label("cat", "Latn")  # FLORES glottocode variant
    assert parse("ajp_Arab") == Label("apc", "Arab")  # retired code -> its replacement
    assert parse("iw") == Label("heb")  # old ISO 639-1 code used by CLD3
    assert parse("un") is None and parse("und") is None and parse("") is None
    assert parse("und_Latn") == Label("und", "Latn")  # GlotLID's script classes
    assert parse("dan") == Label("dan")  # not dropped (CommonLID's table turns dan into None)


def test_macrolanguage_both_ways():
    glot = Matcher([L("fas_Arab"), L("eng_Latn")])
    assert glot.project(L("pes_Arab")) == {L("fas_Arab")}  # gold member, model has the macrolanguage
    assert glot.project(L("prs_Arab")) == {L("fas_Arab")}
    split = Matcher([L("arb_Arab"), L("ary_Arab"), L("eng_Latn")])
    assert split.project(L("ara")) == {L("arb_Arab"), L("ary_Arab")}  # gold macrolanguage, model has members
    assert split.project(L("fas")) == frozenset()  # unsupported



def test_groups_join_the_code():
    # SmolSent "ber" (code fix -> tzm, no script): tzm_Arab must not hide the zgh_Tfng it is grouped with
    m = Matcher([L("tzm_Arab"), L("zgh_Tfng"), L("kab_Latn")])
    assert m.project(L("ber")) == {L("tzm_Arab"), L("zgh_Tfng")}
    assert m.project(L("tzm_Tfng")) == {L("zgh_Tfng")}
    assert Matcher([L("zgh_Tfng")]).project(L("ber")) == {L("zgh_Tfng")}



def test_quechua_groups():
    # split corpus (2026-12-08): quz is merged into quy_Latn; qvc is its own label; old models with que_Latn still match
    new = Matcher([L("quy_Latn"), L("qvn_Latn"), L("qxn_Latn"), L("qvm_Latn"), L("qvc_Latn"), L("qug_Latn")])
    assert new.project(L("quz_Latn")) == {L("quy_Latn")}
    # Quechua I varieties are separate languages here (rules.json "separate"), though the corpus merges them
    assert new.project(L("qvh_Latn")) == frozenset() and new.project(L("qva_Latn")) == frozenset()
    assert new.project(L("qvm_Latn")) == {L("qvm_Latn")}
    assert new.project(L("qvc_Latn")) == {L("qvc_Latn")}
    old = Matcher([L("que_Latn"), L("eng_Latn")])
    assert old.project(L("quz_Latn")) == {L("que_Latn")} and old.project(L("qvc_Latn")) == {L("que_Latn")}


def test_benchmark_rules():
    from lideval.labels import apply_rules
    ss = apply_rules("smolsent", [{"text": "a", "gold": ["kg"]}, {"text": "b", "gold": ["ber"]},
                                  {"text": "c", "gold": ["ber-Latn"]}, {"text": "d", "gold": ["eng"]}])
    assert ss[0]["gold"] == ["kg", "ktu"] and ss[0]["label"] == "kg"  # SmolSent kg also accepts ktu, one class
    assert "kab_Tfng" in ss[1]["gold"] and "ber" not in ss[1]["gold"] and ss[1]["label"] == "ber_Tfng"
    assert "kab_Latn" in ss[2]["gold"] and ss[2]["label"] == "ber_Latn" and ss[3] == {"text": "d", "gold": ["eng"]}
    assert apply_rules("smolsent", ss) == ss  # applying twice changes nothing
    cl = apply_rules("commonlid", [{"text": "a", "gold": ["lin", "fra"]}])
    assert cl[0]["gold"] == ["gkn", "fra"]
    bq = apply_rules("bouquet-paragraph", [{"text": "a", "gold": ["pbs_Latn"]}])
    assert bq[0]["gold"] == ["pbs_Latn", "pmq_Latn"] and bq[0]["label"] == "pbs_Latn"


def test_member_gold_macro_prediction_and_coverage():
    m = Matcher([L("zho_Bopo"), L("cmn_Hani"), L("eng_Latn")])
    assert m.project(L("zho")) == {L("cmn_Hani"), L("zho_Bopo")}  # gold macro: its own code and its members
    assert m.project(L("hak")) == {L("zho_Bopo")}
    assert Matcher([L("arb_Arab")]).project(L("arz_Arab")) == frozenset()  # siblings are not correct
    lines = [{"text": "a", "gold": ["cmn"]}, {"text": "b", "gold": ["hak"]}, {"text": "c", "gold": ["nan"]}]
    r = score(lines, [["zho", 1]] * 3, ["zho"])
    assert r["coverage"] == {"classes": 1, "labels": 3} and r["all"]["accuracy"] == 1.0


def test_alternatives_are_one_class():
    from lideval.score import score
    lines = [{"gold": ["kab_Tfng", "zgh_Tfng"], "label": "ber_Tfng", "text": "x"} for _ in range(2)]
    r = score(lines, [["zgh_Tfng", 0.9], ["kab_Tfng", 0.9]], ["zgh_Tfng", "kab_Tfng", "eng_Latn"])
    assert [c["label"] for c in r["per_class"]] == ["ber_Tfng"] and r["per_class"][0]["recall"] == 1.0


def test_commonlid_cleaning():
    from lideval.benchmarks import clean_web
    rows = [{"id": str(i), "text": f"hello world {i}", "gold": ["eng"]} for i in range(10)]
    rows += [{"id": "u", "text": "https://example.com/x", "gold": ["eng"]}, {"id": "p", "text": "dzień", "gold": ["pol"]}]
    rows += [{"id": "v", "text": "see www.a.org now", "gold": ["eng"]}]
    out = {r["id"]: r["text"] for r in clean_web(rows)}
    assert "u" not in out and out["p"] == "dzień" and out["v"] == "see now" and len(out) == 12


def test_scripts():
    glot = Matcher([L("cmn_Hani"), L("srp_Cyrl"), L("srp_Latn")])
    assert glot.project(L("zho_Hans")) == {L("cmn_Hani")}  # member + Hani covers Hans
    assert glot.project(L("srp_Latn")) == {L("srp_Latn")}  # scripts kept apart when both sides have them
    cld2 = Matcher([L("zh"), L("sr")])  # unscripted model labels
    assert cld2.project(L("cmn_Hans")) == {L("zho")}
    assert cld2.project(L("srp_Cyrl")) == {L("srp")}
    assert Matcher([L("eng_Latn")]).project(L("eng")) == {L("eng_Latn")}  # unscripted gold (CommonLID)


def test_same_language():
    m = Matcher([L("tgl_Latn"), L("que_Latn"), L("fas_Arab"), L("quy_Latn")])
    assert m.project(L("fil")) == {L("tgl_Latn")}  # rules.json same_language
    assert Matcher([L("fil_Latn")]).project(L("tgl_Latn")) == {L("fil_Latn")}  # both ways
    assert m.project(L("quz")) == {L("quy_Latn"), L("que_Latn")}


def test_score_metrics():
    lines = [{"text": "a", "gold": ["pes"]}, {"text": "b", "gold": ["pes"]}, {"text": "c", "gold": ["eng"]},
             {"text": "d", "gold": ["deu"]}]
    preds = [["fas_Arab", 0.9], ["eng_Latn", 0.6], ["eng_Latn", 0.8], ["eng_Latn", 0.5]]
    r = score(lines, preds, ["fas_Arab", "eng_Latn"])
    per = {c["label"]: c for c in r["per_class"]}
    assert per["pes"]["recall"] == 0.5 and per["pes"]["precision"] == 1.0
    assert per["eng"]["recall"] == 1.0 and abs(per["eng"]["precision"] - 1 / 3) < 1e-9
    assert per["deu"]["supported"] is False and r["unsupported"] == ["deu"]
    assert r["cov"]["classes"] == 2 and r["all"]["classes"] == 3
    assert abs(r["cov"]["accuracy"] - 2 / 3) < 1e-9 and r["cov"]["lines"] == 3
    # cov scores only lines of supported gold classes: the deu line predicted eng no longer hurts eng's precision
    cov = {c["label"]: c for c in r["per_class_cov"]}
    assert cov["eng"]["precision"] == 0.5 and per["eng"]["precision"] < cov["eng"]["precision"]


def test_multi_gold_and_shared():
    lines = [{"text": "x", "gold": ["ara", "arb"]}, {"text": "y", "gold": ["eng"]}]
    r1 = score(lines, [["arb_Arab", 1.0], ["eng_Latn", 1.0]], ["arb_Arab", "eng_Latn"])
    assert r1["all"]["accuracy"] == 1.0  # correct if any of the line's gold labels matches
    p2 = [["eng", 1.0], ["eng", 1.0]]
    r2 = score(lines, p2, ["en"])
    s = shared({"a": r1, "b": r2}, {"a": (lines, [["arb_Arab", 1.0], ["eng_Latn", 1.0]], ["arb_Arab", "eng_Latn"], None),
                                    "b": (lines, p2, ["en"], None)})
    assert s["classes"] == ["eng"] and s["b"]["lines"] == 1 and s["b"]["macro_f1"] == 1.0


def test_views_deterministic():
    t = "one two three four five six seven eight nine ten"
    assert view(t, "words5") == view(t, "words5") and len(view(t, "words5").split()) == 5
    assert len(view(t, "chars20")) == 20 and view("short", "chars20") == "short"


def test_local_model_names_differ():
    from lideval.models.fasttext import from_path
    a, b = from_path("runs/a/model.bin"), from_path("runs/b/model.bin")
    assert a.name != b.name and a.name == "fasttext:a/model.bin"


def test_bcms_separate_and_merge():
    from lideval.benchmarks import merge_same_text
    rows = merge_same_text([{"id": "1", "text": "Isti  tekst.", "gold": ["bos_Latn"]},
                            {"id": "2", "text": "Isti tekst.", "gold": ["hrv_Latn"]},
                            {"id": "3", "text": "Drugi.", "gold": ["srp_Latn"]}])
    assert len(rows) == 2 and rows[0]["gold"] == ["bos_Latn", "hrv_Latn"]
    lines = [{"text": "a", "gold": ["bos_Latn"]}, {"text": "b", "gold": ["srp_Latn"]}, {"text": "c", "gold": ["eng_Latn"]}]
    preds = [["hrv_Latn", 0.9], ["bos_Latn", 0.8], ["eng_Latn", 0.9]]
    labels = ["bos_Latn", "hrv_Latn", "srp_Latn", "eng_Latn"]
    r = score(lines, preds, labels)
    assert abs(r["all"]["accuracy"] - 1 / 3) < 1e-9


def test_macro_model_merges_members():
    from lideval.score import score

    lines = [{"text": "a", "gold": ["pes_Arab"]}, {"text": "b", "gold": ["prs_Arab"]}, {"text": "c", "gold": ["fra_Latn"]}]
    preds = [["fas_Arab", 1.0], ["fas_Arab", 1.0], ["fra_Latn", 1.0]]
    r = score(lines, preds, ["fas_Arab", "fra_Latn"])
    assert r["cov"]["classes"] == 2 and r["cov"]["macro_f1"] == 1.0
    fas = [c for c in r["per_class"] if c["label"] == "fas_Arab"][0]
    assert fas["members"] == ["pes_Arab", "prs_Arab"] and fas["gold"] == 2
    # a model with both members keeps them apart
    r = score(lines, [["pes_Arab", 1], ["pes_Arab", 1], ["fra_Latn", 1]], ["pes_Arab", "prs_Arab", "fra_Latn"])
    assert r["cov"]["classes"] == 3 and r["cov"]["macro_f1"] < 1.0


def test_macro_gold_finer_model():
    from lideval.score import score

    lines = [{"text": "a", "gold": ["orm_Latn"]}, {"text": "b", "gold": ["orm_Latn"]}]
    r = score(lines, [["gaz_Latn", 1], ["hae_Latn", 1]], ["gaz_Latn", "hae_Latn"])
    assert r["cov"]["classes"] == 1 and r["cov"]["macro_f1"] == 1.0


def test_macro_and_members_in_benchmark():
    from lideval.score import score

    lines = [{"text": "a", "gold": ["fas"]}, {"text": "b", "gold": ["fas"]}, {"text": "c", "gold": ["pes"]},
             {"text": "d", "gold": ["prs"]}]
    preds = [["pes_Arab", 1], ["prs_Arab", 1], ["pes_Arab", 1], ["prs_Arab", 1]]
    r = score(lines, preds, ["pes_Arab", "prs_Arab"])
    f1 = {c["label"]: c["f1"] for c in r["per_class"]}
    assert f1 == {"fas": 1.0, "pes": 1.0, "prs": 1.0}
    # a macro model: fas, pes and prs are one class
    r = score(lines, [["fas_Arab", 1]] * 4, ["fas_Arab"])
    assert [c["label"] for c in r["per_class"]] == ["fas_Arab"] and r["cov"]["macro_f1"] == 1.0


def test_msa_is_malaysian_malay():
    from lideval.labels import Matcher, parse
    from lideval.score import score

    m = Matcher([parse(c) for c in ["ind_Latn", "zsm_Latn", "min_Latn"]])
    assert m.project(parse("msa")) == frozenset({parse("zsm_Latn")})
    assert m.project(parse("ind")) == frozenset({parse("ind_Latn")})
    # a model's ms is not correct for Indonesian
    assert not Matcher([parse("ms"), parse("en")]).project(parse("ind_Latn"))
    lines = [{"text": "a", "gold": ["msa"]}, {"text": "b", "gold": ["ind"]}]
    r = score(lines, [["ind_Latn", 1], ["ind_Latn", 1]], ["ind_Latn", "zsm_Latn"])
    assert {c["label"]: c["recall"] for c in r["per_class"]} == {"msa": 0.0, "ind": 1.0}


def test_merged_class_named_by_golds_stays_supported():
    from lideval.score import score

    # fil and tgl (no script) both project to tgl_Latn and tgl_Tglg: one class "fil+tgl", still supported
    lines = [{"text": "a", "gold": ["fil"]}, {"text": "b", "gold": ["tgl"]}, {"text": "c", "gold": ["eng"]}]
    r = score(lines, [["tgl_Latn", 1], ["tgl_Latn", 1], ["eng_Latn", 1]], ["tgl_Latn", "tgl_Tglg", "eng_Latn"])
    assert r["unsupported"] == [] and r["cov"]["classes"] == 2 and r["cov"]["macro_f1"] == 1.0
