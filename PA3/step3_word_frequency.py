"""
Step 3: Word Frequency Counter using MapReduce (mrjob)
- Counts word frequency across harry.txt
- Strips punctuation so 'late', 'late,', 'late.' all count as 'late'
- Run: python step3_word_frequency.py harry.txt
"""

import string
from mrjob.job import MRJob
from mrjob.step import MRStep


class WordFrequency(MRJob):

    def steps(self):
        return [MRStep(mapper=self.mapper, reducer=self.reducer)]

    def mapper(self, _, line):
        # Remove punctuation and lowercase each word
        translator = str.maketrans('', '', string.punctuation)
        for word in line.split():
            clean_word = word.translate(translator).lower().strip()
            if clean_word:
                yield clean_word, 1

    def reducer(self, word, counts):
        yield word, sum(counts)


if __name__ == '__main__':
    WordFrequency.run()
