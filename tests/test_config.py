from config import MODEL, PROJECT


def test_project_name():
    assert PROJECT == "slm-125m"


def test_param_count_is_125_8m():
    # Locked target from the guide's expected output line.
    assert MODEL.approx_params() == 125_847_552


def test_vocab_and_shape():
    assert MODEL.vocab_size == 16_384
    assert MODEL.num_hidden_layers == 12
    assert MODEL.hidden_size == 768
    assert MODEL.num_attention_heads == 12
    assert MODEL.num_key_value_heads == 12
