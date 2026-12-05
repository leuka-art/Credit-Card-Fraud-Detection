from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler


def get_sampler(strategy, random_state=42):
    if strategy == "oversampling":
        return RandomOverSampler(random_state=random_state)
    elif strategy == "smote":
        return SMOTE(random_state=random_state)
    elif strategy == "undersampling":
        return RandomUnderSampler(random_state=random_state)
    else:
        raise ValueError("Unknown sampling strategy")