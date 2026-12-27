import unittest

from pydantic import ValidationError

from classifier import classify_by_rules
from models import Classification


class Tests(unittest.TestCase):
    def test_cases(self):
        cases = [("Motor wiring is damaged", "Electrical", "High"),
                 ("Conveyor belt is making noise", "Mechanical", "Medium"),
                 ("Temperature sensor is not responding", "Sensor", "Medium"),
                 ("Something is wrong with the machine", "Unknown", "Medium")]
        for text, category, priority in cases:
            result = classify_by_rules(text)
            self.assertEqual((result.category, result.priority), (category, priority), text)

    def test_rejects_invalid_priority(self):
        with self.assertRaises(ValidationError):
            Classification(category="Sensor", priority="Urgent", reason="x")


if __name__ == "__main__":
    unittest.main()
