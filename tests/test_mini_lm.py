from app.nlp_basics.mini_lm import BigramLanguageModel


def test_bigram_language_model_learns_next_token_distribution_and_generates_deterministically():
    model = BigramLanguageModel().fit("ababab")
    assert model.next_token_distribution("a")["b"] == 1.0
    assert model.generate("a", max_new_tokens=4, seed=7) == "ababa"
