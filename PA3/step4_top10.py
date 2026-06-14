"""
Step 4: Top 10 Most Frequent Words using MapReduce (mrjob)
- Uses two MapReduce steps:
    Step 1: Count word frequencies (same as Step 3)
    Step 2: Sort by frequency descending, emit top 10
- Run: python step4_top10_words.py harry.txt
"""

import string
from mrjob.job import MRJob
from mrjob.step import MRStep


class TopTenWords(MRJob):

    def steps(self):
        return [
            MRStep(mapper=self.mapper_count,
                   reducer=self.reducer_count),
            MRStep(mapper=self.mapper_swap,
                   reducer=self.reducer_top10)
        ]

    # ---------- Step 1: count words ----------

    def mapper_count(self, _, line):
        translator = str.maketrans('', '', string.punctuation)
        for word in line.split():
            clean_word = word.translate(translator).lower().strip()
            if clean_word:
                yield clean_word, 1

    def reducer_count(self, word, counts):
        yield word, sum(counts)

    # ---------- Step 2: sort & top-10 ----------

    def mapper_swap(self, word, count):
        # Emit with negated count so natural sort gives highest first
        yield None, (count, word)

    def reducer_top10(self, _, word_count_pairs):
        # Collect all, sort descending by count, emit top 10
        top = sorted(word_count_pairs, key=lambda x: -x[0])[:10]
        rank = 1
        for count, word in top:
            yield rank, (word, count)
            rank += 1


if __name__ == '__main__':
    TopTenWords.run()
