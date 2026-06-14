from mrjob.job import MRJob
import csv
from io import StringIO

class MiniIrisStats(MRJob):
    def mapper(self, _, line):
        row = next(csv.reader(StringIO(line)))
        if row[0] == "sepal_length":
            return

        sepal_length = float(row[0])
        petal_width = float(row[3])
        flower_class = row[4].strip().lower()

        yield "min_sepal_length", sepal_length

        if flower_class == "setosa":
            yield "setosa_petal_width", (petal_width, 1)

    def reducer(self, key, values):
        if key == "min_sepal_length":
            yield key, min(values)
        elif key == "setosa_petal_width":
            total = 0.0
            count = 0
            for petal_width, c in values:
                total += petal_width
                count += c
            yield key, total / count

if __name__ == '__main__':
    MiniIrisStats.run()
