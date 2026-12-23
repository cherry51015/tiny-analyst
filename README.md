# Tiny Analyst

### *A 0.6B model that learned to read financial news in under 4 minutes.*

Before training, this model called **every single sentence** good news. Profit warning? Positive. Layoffs? Positive.

One pass over 3,386 examples on a free Colab GPU later, it gets **87.0%** of 968 sentences it had never seen right.

![Macro F1 for each model: base 14.7%, always neutral 24.8%, QLoRA rank 16 76.8%, LoRA rank 16 77.9%, LoRA rank 8 85.8%](assets/results.png)

I built this to answer three questions properly, with numbers instead of opinions:

1. How much does fine-tuning really help a tiny model?
2. Do you lose anything by training in 4-bit (QLoRA) instead of regular LoRA?
3. Does a bigger LoRA rank mean a better model?

**Qwen3-0.6B · PyTorch · Hugging Face TRL + PEFT · LoRA · QLoRA · bitsandbytes**

---

## The short version

Tested on 968 sentences the model never trained on.

| | Base model | **LoRA r=8** | LoRA r=16 | QLoRA r=16 |
|---|---|---|---|---|
| **Macro F1** | 14.7% | **85.8%** | 77.9% | 76.8% |
| Accuracy | 28.2% | **87.0%** | 81.5% | 81.1% |
| F1: negative | 0.0% | **87.1%** | 80.8% | 77.6% |
| F1: neutral | 0.0% | **89.8%** | 86.5% | 86.5% |
| F1: positive | 44.0% | **80.4%** | 66.5% | 66.4% |
| Training time | – | 3.1 min | 3.8 min | 3.7 min |
| Adapter size | – | **19.3 MB** | 38.5 MB | 38.5 MB |

**What I learned**

- **Fine-tuning made the difference between useless and useful.** The gain over the base model is far beyond luck
  (McNemar p < 0.001 for the rank 16 models).
- **The smallest adapter won.** Rank 8 beat rank 16 by 8 points with a file half the size. I didn't expect that.
- **4-bit training cost almost nothing in quality.** At the same rank, QLoRA landed 1.1 points behind LoRA, and I can't call that a real gap
  (p = 0.6). The two models gave the same answer on 97% of the test sentences.
- **It also didn't save much here.** Only 0.33 GB of GPU memory (4.93 GB down to 4.60 GB). More on that below.

## Let's be fair about that 14.7%

"14.7% to 85.8%" looks dramatic, so here is the context you need to judge it.

The base model wasn't half-right. It answered "positive" 968 times out of 968. It could follow the format, it just couldn't
do the task with this prompt. A better prompt or a few examples might have helped it, and I haven't tested that.

A tougher comparison is a "model" that always says *neutral*, the most common label:

| | Accuracy | Macro F1 |
|---|---|---|
| Always say "neutral" | 59.4% | 24.8% |
| Tiny Analyst (LoRA r=8) | **87.0%** | **85.8%** |

That's the gap I'd actually stand behind.

---

## How it works

```mermaid
flowchart LR
    A[Financial PhraseBank<br/>4,838 unique sentences] --> B[Remove duplicates<br/>then split 70 / 10 / 20]
    B --> C[Train<br/>3,386]
    B --> D[Validation<br/>484]
    B --> E[Test<br/>968]
    C --> F[Qwen3-0.6B<br/>+ LoRA or QLoRA]
    F --> D
    D -->|pick the best rank| G[Rank 8]
    G --> E
    E --> H[F1, significance tests,<br/>error analysis]
```

The model reads one sentence and replies with one word: `positive`, `negative` or `neutral`.

```
"Operating profit rose to EUR 13.1 mn from EUR 8.7 mn a year earlier."   → positive
"The company will cut 200 jobs after a sharp fall in orders."            → negative
"The annual general meeting will be held in Helsinki on 12 March."       → neutral
```

---

## Why I did it this way (and not the other way)

**Why a 0.6B model and not a 7B?**
A 7B model would probably score higher. But it's slower, heavier, and overkill for picking one of three words. I wanted to
see how far something that trains on a free GPU can go.

**Why fine-tune instead of just prompting a big LLM?**
For a handful of headlines, I'd use an API and move on. Fine-tuning starts to make sense when you have lots of the same
small task, want the data to stay on your own machine, or don't want to pay per call.

**Why LoRA and not full fine-tuning?**
At rank 8, LoRA trains about 5 million extra weights and leaves the original model alone. What you save at the end is a
19.3 MB file, not a second copy of the whole model. With only 3,386 examples, I also didn't want to give the model that much freedom to
memorise.

**Then why try QLoRA too?**
Everyone says "use QLoRA, it saves memory". I wanted to see the bill. On a 0.6B model, the weights are only around 1.2 GB to
begin with, so squeezing them to 4-bit can't save much; most of the memory goes to training itself. On a 7B model the same
trick would save gigabytes. **My takeaway: QLoRA is a big-model tool. At this size, plain LoRA is the simpler choice.**

**Why is `lora_alpha` always equal to the rank?**
LoRA scales its updates by `alpha / r`. If I changed the rank and left alpha alone, I'd be changing two things at once and
wouldn't know which one mattered. Keeping them equal means only the rank changes.

**Why macro F1 and not accuracy?**
59% of the test sentences are neutral. A lazy model gets 59% accuracy by never having an opinion. Macro F1 gives all three
classes equal weight, so ignoring the small ones hurts.

**Why a separate validation set?**
Rank 8 was picked on validation, and only then scored on the test set. If you pick your best model using the test
set, your test score stops meaning anything.

**Why remove duplicates before splitting?**
If the same sentence lands in both train and test, the model gets marks for remembering, not understanding.

**Why turn off Qwen's thinking mode?**
The answer is one word. Letting it write a paragraph of reasoning first would make it slower for a task this small.

---

## Where it goes wrong

![Confusion matrices before and after fine-tuning. The base model says positive every time; the fine-tuned model is mostly right but sends 131 positive sentences to neutral](assets/confusion.png)

I did this part on the rank 16 model, before rank 8 turned out to be better. There's a very clear pattern in its mistakes:
**it's cautious, not confused.** It mistook bad news for good only 3 times in 968, and good for bad 0 times.

Out of 179 mistakes, **166 (93%)** were sentences with an opinion that it played safe on and called neutral.

| | What it means |
|---|---|
| When it says positive or negative, it's right **95%** of the time | You can trust it when it speaks up |
| But it only catches **52%** of the positive sentences | It misses about half the good news |
| ...and **68%** of the negative ones | Better, still not enough |

Some misses are fair. *"A profit is still on target."* is labelled positive. Is it? You could argue either way, and this
version of the dataset keeps sentences that only half the human annotators agreed on.

Others are plain mistakes:

> *"Finnish media group Talentum has issued a profit warning."* → it said **neutral**

And my favourite kind. All 3 times it called bad news good, a bad number was going **up**:

> *"Operating loss **increased** to EUR 17mn from a loss of EUR 10.8 mn in 2005."* → it said **positive**

It seems to have learned that "increased" is good without always checking *what* increased.

**Rank 8 helps exactly where this one struggled.** F1 on positive sentences goes from 66.5% to 80.4%, the biggest jump of the
three classes.

---

## The rank study: smaller did better

![Macro F1 by LoRA rank. Rank 8 scores 86.9% on validation and 85.8% on test; rank 16 scores 75.9% and 77.9%; rank 32 scores 76.8% on validation](assets/ranks.png)

I expected a gentle climb or a flat line. Instead, the smallest adapter won clearly.

Rank 16 was my starting setup. When rank 8 came out on top on validation, I scored it on the test set once to see if it was
real. It held up: 86.9% became 85.8%.

**Is it luck?** On this test set, no. Rank 8 made 126 mistakes and rank 16 made 179, a gap that stays significant even in the
least favourable case (p = 0.003). **But I trained each rank only once**, so I can't yet say "rank 8 is always better", only
that this rank 8 model is better than this rank 16 one.

My guess is that picking one of three words is a simple job, and a bigger adapter just doesn't have much extra to learn. I'd
need more runs to prove it.

---

## Run it yourself

1. Open `tiny_analyst.ipynb` in Google Colab
2. **Runtime → Change runtime type → T4 GPU**
3. Run the cells from top to bottom. The four training runs took about 13 minutes in total.

Want your results to survive a disconnect? Keep `USE_DRIVE = True` in the setup cell. Finished runs get skipped next time.

```
tiny-analyst/
├── tiny_analyst.ipynb     everything: data, training, evaluation, error analysis
├── results/               raw scores and predictions behind every number above
├── assets/                charts used on this page
└── requirements.txt
```

## What this project doesn't prove

- One seed per setup, so small differences shouldn't be read as real ones.
- I only tried one prompt, and no few-shot baseline.
- The data is mostly Finnish company news in English, from years ago. Don't expect the same score on tweets or Indian markets.
- The detailed error analysis is on the rank 16 model, not the final rank 8 one.
- It reads one sentence at a time, with no context around it.
- It's a learning project. Please don't trade on it.

## What I'd do next

1. Repeat every rank with 3 seeds, and try rank 4, to see if smaller really is better.
2. Give the base model a few examples in the prompt, for a tougher baseline.
3. Go after the caution problem: weight the positive and negative classes more, and see how much precision it costs.

## Credits

- The training workflow and starting hyperparameters follow [Venelin Valkov's fine-tuning tutorial](https://www.youtube.com/watch?v=jftzWenANnw).
  The dataset, the QLoRA comparison, the rank study, the statistical tests and the error analysis are additions.
- Data: [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014), CC BY-NC-SA 3.0,
  so non-commercial use only. `results/errors.csv` includes sentences from it.
- Base model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

---

Built by [Sri Naga Charani](https://github.com/cherry51015). If you spot something I got wrong, open an issue. I'd like to know.
