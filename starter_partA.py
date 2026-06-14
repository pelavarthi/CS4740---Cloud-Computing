from mrjob.job import MRJob
import csv
from io import StringIO

class MiniIrisStats(MRJob):
    def mapper(self, _, line):
        reader = csv.reader(StringIO(line))
        for row in reader:
            if row[0] == 'sepal_length':
                return
            species = row[4]
            sepal_length = float(row[0])
            sepal_width  = float(row[1])
            petal_length = float(row[2])
            petal_width  = float(row[3])

            yield (species, 'sepal_length'), sepal_length
            yield (species, 'sepal_width'),  sepal_width
            yield (species, 'petal_length'), petal_length
            yield (species, 'petal_width'),  petal_width

    def reducer(self, key, values):
        vals = list(values)
        minimum = min(vals)
        average = sum(vals) / len(vals)
        yield key, {'min': minimum, 'avg': round(average, 2)}

if __name__ == '__main__':
    MiniIrisStats.run()
