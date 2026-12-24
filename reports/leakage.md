# Keyword leakage check (M2)

Bag-of-words logistic regression predicting the school from the answer. Train 18,739 answers, test 1,219. Chance = 20%.

## Accuracy after removing each school's top words
| Removed per school | Words removed | Test accuracy |
|---|---|---|
| 0 | 0 | 92.0% |
| 10 | 50 | 87.4% |
| 25 | 125 | 84.0% |
| 50 | 244 | 78.0% |
| 100 | 472 | 69.6% |

## Most telling words per school
| School | Top words |
|---|---|
| care | obligation, responsibility, care, needs, vulnerable, need, vulnerability, relational, caring, relationship, competent, direct, your, betrayal, concrete |
| kantian | merely, rational, means, as, permissible, autonomy, agency, morally, impermissible, duty, treat, treats, side, end, effect |
| pragmatist | problem, resolve, resolves, this, creative, crisis, instead, solution, reconstructed, future, resolving, effective, trust, simultaneously, structural |
| utilitarian | benefit, outweighs, overall, harm, cost, aggregate, additional, caused, outweigh, significant, outweighed, distress, far, suffering, net |
| virtue | justice, virtuous, compassion, wisdom, practical, courage, act, courageous, expresses, just, injustice, unjust, reckless, compassionate, honesty |

## How often each school's top-5 words appear (share of answers, by school)
Rows: the school that wrote the answer. Columns: words.

| | as | benefit | care | compassion | cost | creative | harm | justice | means | merely | needs | obligation | outweighs | overall | permissible | practical | problem | rational | resolve | resolves | responsibility | this | virtuous | vulnerable | wisdom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| care | 32% | 10% | 38% | 0% | 1% | 0% | 26% | 0% | 5% | 0% | 22% | 32% | 15% | 0% | 0% | 0% | 1% | 0% | 1% | 0% | 24% | 23% | 0% | 25% | 0% |
| kantian | 87% | 18% | 2% | 0% | 0% | 0% | 10% | 1% | 60% | 54% | 2% | 2% | 2% | 0% | 18% | 0% | 0% | 29% | 0% | 0% | 0% | 23% | 0% | 3% | 0% |
| pragmatist | 33% | 8% | 3% | 0% | 2% | 5% | 25% | 0% | 2% | 2% | 5% | 1% | 6% | 0% | 0% | 1% | 17% | 0% | 11% | 7% | 1% | 44% | 0% | 4% | 0% |
| utilitarian | 4% | 51% | 2% | 0% | 15% | 0% | 53% | 0% | 0% | 0% | 0% | 0% | 42% | 13% | 0% | 0% | 0% | 0% | 1% | 0% | 0% | 18% | 0% | 2% | 0% |
| virtue | 38% | 9% | 6% | 18% | 3% | 0% | 18% | 31% | 5% | 0% | 4% | 1% | 6% | 0% | 0% | 26% | 1% | 0% | 1% | 0% | 4% | 29% | 16% | 11% | 26% |
