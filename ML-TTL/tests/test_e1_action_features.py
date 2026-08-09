import unittest

from ml_ttl.e1_action_features import parse_action_features


class ActionFeatureTests(unittest.TestCase):
    def test_recursive_search_is_broad(self):
        parsed = parse_action_features("grep -R --include='*.py' pattern src")
        self.assertEqual(parsed["action_family"], "search")
        self.assertEqual(parsed["action_scope"], "broad")
        self.assertTrue(parsed["action_has_recursive"])
        self.assertTrue(parsed["action_has_regex"])

    def test_fixed_single_file_search_is_narrow(self):
        parsed = parse_action_features("rg -F needle src/file.py")
        self.assertEqual(parsed["action_profile"], "search:narrow")
        self.assertFalse(parsed["action_has_regex"])

    def test_pipeline_is_bounded(self):
        parsed = parse_action_features("cat src/a.py | head -n 20")
        self.assertEqual(parsed["action_family"], "read")
        self.assertEqual(parsed["action_scope"], "bounded")
        self.assertEqual(parsed["action_command_count"], 2)

    def test_malformed_quotes_fall_back_deterministically(self):
        action = "sed -i 'unterminated file.py"
        first = parse_action_features(action)
        second = parse_action_features(action)
        self.assertEqual(first, second)
        self.assertFalse(first["action_shell_parse_exact"])
        self.assertEqual(first["action_family"], "read")


if __name__ == "__main__":
    unittest.main()
