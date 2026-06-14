"""
Step 2: Iris Dataset Analysis using MapReduce (mrjob)
Computes:
  1) Minimum sepal length
  2) Maximum petal width
  3) Average sepal width for Iris-setosa
  4) Difference in average sepal vs petal length for non-Iris-setosa
"""

from mrjob.job import MRJob
from mrjob.step import MRStep


class IrisAnalysis(MRJob):

    def steps(self):
        return [MRStep(mapper=self.mapper, reducer=self.reducer)]

    def mapper(self, _, line):
        line = line.strip()
        if not line:
            return
        parts = line.split(',')
        if len(parts) != 5:
            return

        sepal_length = float(parts[0])
        sepal_width  = float(parts[1])
        petal_length = float(parts[2])
        petal_width  = float(parts[3])
        species      = parts[4].strip()

        # Q1: minimum sepal length — emit every sepal length under key 'min_sepal_length'
        yield 'min_sepal_length', sepal_length

        # Q2: maximum petal width — emit every petal width under key 'max_petal_width'
        yield 'max_petal_width', petal_width

        # Q3: average sepal width for Iris-setosa
        if species == 'Iris-setosa':
            yield 'setosa_sepal_width', (sepal_width, 1)

        # Q4: difference in average sepal vs petal length for non-Iris-setosa
        if species != 'Iris-setosa':
            yield 'non_setosa_sepal_length', (sepal_length, 1)
            yield 'non_setosa_petal_length', (petal_length, 1)

    def reducer(self, key, values):
        if key == 'min_sepal_length':
            yield key, min(values)

        elif key == 'max_petal_width':
            yield key, max(values)

        elif key == 'setosa_sepal_width':
            total, count = 0.0, 0
            for (val, cnt) in values:
                total += val
                count += cnt
            yield key, round(total / count, 4)

        elif key in ('non_setosa_sepal_length', 'non_setosa_petal_length'):
            total, count = 0.0, 0
            for (val, cnt) in values:
                total += val
                count += cnt
            yield key, round(total / count, 4)


if __name__ == '__main__':
    IrisAnalysis.run()
