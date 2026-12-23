def extractor(tagged_sents):
    # Extract raw words and corresponding tags for comparison
    raw_sents = [[word for word, tag in sent] for sent in tagged_sents]
    true_tags = [[tag for word, tag in sent] for sent in tagged_sents]

    # Get list of states (POS tags)
    all_tags = list(set(tag for sent in tagged_sents for _, tag in sent))

    return raw_sents, true_tags, all_tags