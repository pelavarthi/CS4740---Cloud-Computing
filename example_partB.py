from mrjob.job import MRJob
import re

class MiniWordCount(MRJob):
    def mapper(self, _, line):
        line = line.lower()
        line = re.sub(r"[^a-z0-9\s]", "", line)
        for word in line.split():
            yield word, 1

    def reducer(self, word, counts):
        yield word, sum(counts)

if __name__ == '__main__':
    MiniWordCount.run()
