import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ml_ttl.e1c_cleanup as cleanup
from ml_ttl.e1c_cleanup import CleanupError, run_image_cleanup


IMAGE_ID = "sha256:" + "a" * 64
IMAGE = (
    "docker.io/swebench/"
    "sweb.eval.x86_64.owner_1776_repo-2:latest"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _make_result_run(root: Path, *, decision: str = "TRACE_PILOT_PASS") -> Path:
    result_run = root / "results" / "pilot_block"
    status_path = result_run / "summary" / "status.json"
    artifact_path = result_run / "summary" / "bundle_audit.json"
    manifest_path = result_run / "hashes" / "MANIFEST.json"
    _write_json(
        status_path,
        {
            "schema_version": "ml_ttl_e1c_collection_result_v1",
            "run_id": result_run.name,
            "stage": "pilot",
            "decision": decision,
            "finished_at_utc": "2026-07-28T00:00:00+00:00",
        },
    )
    _write_json(artifact_path, {"passed": True})
    outputs = [status_path, artifact_path]
    _write_json(
        manifest_path,
        {
            "schema_version": "ml_ttl_e1c_manifest_v1",
            "outputs": [
                {"path": str(path.resolve()), "sha256": _sha256(path)}
                for path in outputs
            ],
            "docker_images": [
                {
                    "available": True,
                    "instance_id": "owner__repo-2",
                    "image": IMAGE,
                    "image_id": IMAGE_ID,
                }
            ],
        },
    )
    return result_run


def _completed(
    command: list[str],
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)


def _docker_runner(commands: list[list[str]]):
    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[:3] == ["docker", "image", "inspect"]:
            payload = {
                "Id": IMAGE_ID,
                "RepoDigests": ["example@sha256:" + "b" * 64],
                "Size": 1234,
            }
            return _completed(command, stdout=json.dumps(payload) + "\n")
        if command[:2] == ["docker", "ps"]:
            return _completed(command)
        if command == ["docker", "image", "rm", IMAGE]:
            return _completed(command, stdout=f"Untagged: {IMAGE}\n")
        raise AssertionError(f"unexpected command: {command}")

    return run


class E1cCleanupTest(unittest.TestCase):
    def test_default_mode_audits_without_removing_images(self):
        commands = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_run = _make_result_run(root)
            ledger = root / "ops" / "audit.jsonl"
            with mock.patch.object(
                cleanup, "_run_command", side_effect=_docker_runner(commands)
            ):
                summary = run_image_cleanup(result_run, ledger)

            records = [
                json.loads(line)
                for line in ledger.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(summary["mode"], "audit_only")
        self.assertEqual(summary["removed_count"], 0)
        self.assertEqual(records[-1]["event"], "complete")
        self.assertFalse(
            any(
                command[:3] == ["docker", "image", "rm"]
                for command in commands
            )
        )

    def test_execute_removes_only_the_exact_manifest_tag_without_force(self):
        commands = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_run = _make_result_run(root)
            ledger = root / "ops" / "execute.jsonl"
            with mock.patch.object(
                cleanup, "_run_command", side_effect=_docker_runner(commands)
            ):
                summary = run_image_cleanup(result_run, ledger, execute=True)

        removal_commands = [
            command
            for command in commands
            if command[:3] == ["docker", "image", "rm"]
        ]
        self.assertEqual(removal_commands, [["docker", "image", "rm", IMAGE]])
        self.assertNotIn("--force", removal_commands[0])
        self.assertFalse(any("prune" in command for command in commands))
        self.assertEqual(summary["removed_count"], 1)

    def test_container_reference_blocks_cleanup_before_removal(self):
        commands = []

        def runner(command: list[str]) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            if command[:3] == ["docker", "image", "inspect"]:
                return _completed(
                    command,
                    stdout=json.dumps({"Id": IMAGE_ID, "Size": 1234}) + "\n",
                )
            if command[:2] == ["docker", "ps"]:
                return _completed(command, stdout="container-id\n")
            raise AssertionError(f"unexpected command: {command}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_run = _make_result_run(root)
            with mock.patch.object(cleanup, "_run_command", side_effect=runner):
                with self.assertRaisesRegex(
                    CleanupError, "container ancestor references"
                ):
                    run_image_cleanup(
                        result_run,
                        root / "ops" / "blocked.jsonl",
                        execute=True,
                    )

        self.assertFalse(
            any(
                command[:3] == ["docker", "image", "rm"]
                for command in commands
            )
        )

    def test_live_image_id_mismatch_blocks_cleanup(self):
        commands = []

        def runner(command: list[str]) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            if command[:3] == ["docker", "image", "inspect"]:
                payload = {"Id": "sha256:" + "c" * 64, "Size": 1234}
                return _completed(command, stdout=json.dumps(payload) + "\n")
            raise AssertionError(f"unexpected command: {command}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_run = _make_result_run(root)
            with mock.patch.object(cleanup, "_run_command", side_effect=runner):
                with self.assertRaisesRegex(
                    CleanupError, "live Docker image ID differs"
                ):
                    run_image_cleanup(
                        result_run,
                        root / "ops" / "mismatch.jsonl",
                        execute=True,
                    )

        self.assertFalse(
            any(
                command[:3] == ["docker", "image", "rm"]
                for command in commands
            )
        )

    def test_failed_run_is_rejected_before_docker_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_run = _make_result_run(root, decision="COLLECTION_FAILED")
            with mock.patch.object(cleanup, "_run_command") as run:
                with self.assertRaisesRegex(CleanupError, "not a PASS"):
                    run_image_cleanup(
                        result_run, root / "ops" / "rejected.jsonl"
                    )

        run.assert_not_called()

    def test_manifest_output_hash_mismatch_blocks_docker_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_run = _make_result_run(root)
            (result_run / "summary" / "bundle_audit.json").write_text(
                "changed\n", encoding="utf-8"
            )
            with mock.patch.object(cleanup, "_run_command") as run:
                with self.assertRaisesRegex(CleanupError, "hash mismatch"):
                    run_image_cleanup(
                        result_run, root / "ops" / "rejected.jsonl"
                    )

        run.assert_not_called()

    def test_existing_ledger_fails_before_docker_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_run = _make_result_run(root)
            ledger = root / "ops" / "existing.jsonl"
            ledger.parent.mkdir(parents=True)
            ledger.write_text("reserved\n", encoding="utf-8")
            with mock.patch.object(cleanup, "_run_command") as run:
                with self.assertRaises(FileExistsError):
                    run_image_cleanup(result_run, ledger)

        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
