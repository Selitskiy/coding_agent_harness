import errno
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.project_setup import MANIFEST_NAME, inspect_project_tarball, prepare_project


class ProjectSetupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "project.tar"
        self.sandbox = self.root / "sandbox"

    def tarball(self, members, path=None, mode="w"):
        path = path or self.source
        with tarfile.open(path, mode) as archive:
            for name, content in members.items():
                if isinstance(content, tarfile.TarInfo):
                    archive.addfile(content)
                else:
                    info = tarfile.TarInfo(name)
                    data = content.encode() if isinstance(content, str) else content
                    info.size = len(data)
                    info.mode = 0o755 if name.endswith(".sh") else 0o644
                    archive.addfile(info, io.BytesIO(data))
        return path

    def test_inspection_is_read_only_and_preparation_clears_all_existing_contents(self):
        self.tarball({"new-project/main.py": "new\n"})
        plan = inspect_project_tarball(self.source, self.sandbox)
        self.assertFalse(self.sandbox.exists())
        self.assertFalse(plan["prepared"])
        self.assertEqual(plan["project_roots"], ["new-project"])
        self.assertEqual(plan["cleanup_scope"], "sandbox_contents")
        self.assertEqual(plan["cleanup_paths"], [])
        self.sandbox.mkdir()
        old_archive = self.tarball({"old-project/main.py": "old\n"}, self.sandbox / self.source.name)
        (self.sandbox / "old-project").mkdir()
        (self.sandbox / "old-project/stale.py").write_text("stale")
        (self.sandbox / "new-project").mkdir()
        (self.sandbox / "new-project/obsolete.py").write_text("obsolete")
        unrelated = self.sandbox / "unrelated.txt"
        unrelated.write_text("remove")
        (self.sandbox / ".hidden").write_text("remove")
        (self.sandbox / ".cache").mkdir()
        (self.sandbox / ".cache/stale").write_text("remove")
        original_children = sorted(str(path) for path in self.sandbox.iterdir())
        plan = inspect_project_tarball(self.source, self.sandbox)
        self.assertEqual(plan["cleanup_paths"], original_children)
        self.assertEqual(unrelated.read_text(), "remove")
        self.assertEqual(sorted(str(path) for path in self.sandbox.iterdir()), original_children)
        result = prepare_project(self.source, self.sandbox)
        self.assertTrue(result["prepared"])
        self.assertEqual(result["project_roots"], ["new-project"])
        self.assertFalse((self.sandbox / "old-project").exists())
        self.assertFalse((self.sandbox / "new-project/obsolete.py").exists())
        self.assertEqual((self.sandbox / "new-project/main.py").read_text(), "new\n")
        self.assertEqual(old_archive.read_bytes(), self.source.read_bytes())
        self.assertEqual(result["archive_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertFalse(unrelated.exists())
        self.assertCountEqual(result["removed_paths"], original_children)
        self.assertEqual(sorted(path.name for path in self.sandbox.iterdir()),
                         [MANIFEST_NAME, "new-project", self.source.name])

    def test_repeated_preparation_removes_previous_archive_and_changed_roots(self):
        self.tarball({"previous/file": "old"})
        prepare_project(self.source, self.sandbox)
        previous_copy = self.sandbox / self.source.name
        source = self.tarball({"replacement/file": "new"}, self.root / "replacement.tar")
        result = prepare_project(source, self.sandbox)
        self.assertFalse(previous_copy.exists())
        self.assertFalse((self.sandbox / "previous").exists())
        self.assertEqual((self.sandbox / "replacement/file").read_text(), "new")
        manifest = json.loads((self.sandbox / MANIFEST_NAME).read_text())
        self.assertEqual(manifest["copied_tarball"], source.name)
        self.assertIn(str(previous_copy), result["removed_paths"])

    def test_corrupt_old_copy_and_manifest_do_not_prevent_restoring_current_seed(self):
        self.tarball({"project/file": "fresh"})
        self.sandbox.mkdir()
        (self.sandbox / self.source.name).write_bytes(b"broken old archive")
        (self.sandbox / MANIFEST_NAME).write_text("invalid manifest")
        (self.sandbox / "project").mkdir()
        (self.sandbox / "project/old").write_text("old")
        result = prepare_project(self.source, self.sandbox)
        self.assertEqual((self.sandbox / "project/file").read_text(), "fresh")
        self.assertFalse((self.sandbox / "project/old").exists())
        self.assertEqual((self.sandbox / self.source.name).read_bytes(), self.source.read_bytes())
        self.assertEqual(result["notes"], [])
        manifest = json.loads((self.sandbox / MANIFEST_NAME).read_text())
        self.assertEqual(manifest["project_roots"], ["project"])

    def test_tampered_manifest_is_replaced_without_following_claimed_paths(self):
        self.tarball({"project/file": "fresh"})
        prepare_project(self.source, self.sandbox)
        unrelated = self.root / "unrelated"
        unrelated.mkdir()
        keep = unrelated / "keep.txt"
        keep.write_text("keep")
        manifest_path = self.sandbox / MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text())
        manifest["project_roots"].append("../unrelated")
        manifest_path.write_text(json.dumps(manifest))
        prepare_project(self.source, self.sandbox)
        self.assertEqual(keep.read_text(), "keep")
        self.assertEqual((self.sandbox / "project/file").read_text(), "fresh")
        self.assertEqual(json.loads(manifest_path.read_text())["project_roots"], ["project"])

    def test_symlink_manifest_is_unlinked_without_modifying_its_target(self):
        self.tarball({"project/file": "fresh"})
        self.sandbox.mkdir()
        external_manifest = self.root / "external-manifest"
        external_manifest.write_text("keep")
        manifest_path = self.sandbox / MANIFEST_NAME
        manifest_path.symlink_to(external_manifest)
        prepare_project(self.source, self.sandbox)
        self.assertEqual(external_manifest.read_text(), "keep")
        self.assertFalse(manifest_path.is_symlink())
        self.assertEqual(json.loads(manifest_path.read_text())["project_roots"], ["project"])

    def test_gzip_flat_files_safe_links_and_executable_modes(self):
        hardlink = tarfile.TarInfo("./project/hard")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "./project/run.sh"
        symlink = tarfile.TarInfo("./project/link")
        symlink.type = tarfile.SYMTYPE
        symlink.linkname = "../README"
        source = self.tarball({"./README": "readme", "./project/run.sh": "#!/bin/sh\n", hardlink.name: hardlink,
                               symlink.name: symlink}, self.root / "project.tar.gz", mode="w:gz")
        prepare_project(source, self.sandbox)
        self.assertEqual((self.sandbox / "project/link").read_text(), "readme")
        self.assertEqual(os.stat(self.sandbox / "project/hard").st_ino,
                         os.stat(self.sandbox / "project/run.sh").st_ino)
        self.assertTrue(os.access(self.sandbox / "project/run.sh", os.X_OK))

    def test_cross_filesystem_archive_installation_preserves_project_hardlinks(self):
        hardlink = tarfile.TarInfo("project/hard")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "project/file"
        self.tarball({"project/file": "fresh", hardlink.name: hardlink})
        with patch("agent_harness.project_setup.os.rename", side_effect=OSError(errno.EXDEV, "cross-device")) as rename:
            prepare_project(self.source, self.sandbox)
        self.assertTrue(rename.called)
        self.assertEqual((self.sandbox / "project/file").read_text(), "fresh")
        self.assertEqual(os.stat(self.sandbox / "project/file").st_ino,
                         os.stat(self.sandbox / "project/hard").st_ino)
        self.assertEqual((self.sandbox / self.source.name).read_bytes(), self.source.read_bytes())

    def test_removes_top_level_symlinks_without_deleting_their_targets(self):
        self.tarball({"project/file": "new"})
        external = self.root / "external"
        external.mkdir()
        (external / "keep").write_text("keep")
        self.sandbox.mkdir()
        (self.sandbox / "project").symlink_to(external, target_is_directory=True)
        unrelated_link = self.sandbox / "unrelated-link"
        unrelated_link.symlink_to(external / "keep")
        dangling_link = self.sandbox / "dangling-link"
        dangling_link.symlink_to(self.root / "missing")
        result = prepare_project(self.source, self.sandbox)
        self.assertEqual((external / "keep").read_text(), "keep")
        self.assertFalse((self.sandbox / "project").is_symlink())
        self.assertEqual((self.sandbox / "project/file").read_text(), "new")
        self.assertFalse(unrelated_link.is_symlink())
        self.assertFalse(dangling_link.is_symlink())
        self.assertIn(str(dangling_link), result["removed_paths"])

    def test_unsafe_archives_leave_existing_project_untouched(self):
        self.sandbox.mkdir()
        (self.sandbox / "project").mkdir()
        old_file = self.sandbox / "project/old"
        old_file.write_text("old")
        symlink = tarfile.TarInfo("project/link")
        symlink.type = tarfile.SYMTYPE
        symlink.linkname = "../../outside"
        fifo = tarfile.TarInfo("project/fifo")
        fifo.type = tarfile.FIFOTYPE
        hardlink = tarfile.TarInfo("project/hard")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "../../outside"
        for members in ({"../outside": "bad"}, {"/absolute": "bad"},
                        {"project/link": symlink}, {"project/fifo": fifo}, {"project/hard": hardlink},
                        {"project": "file", "project/nested": "bad"},
                        {MANIFEST_NAME: "bad"}, {self.source.name: "bad"}):
            with self.subTest(members=list(members)):
                self.tarball(members)
                with self.assertRaises(ValueError):
                    prepare_project(self.source, self.sandbox)
                self.assertEqual(old_file.read_text(), "old")
                self.assertFalse((self.sandbox / self.source.name).exists())

    def test_symlink_chain_cannot_escape_via_reduced_directory_depth(self):
        first = tarfile.TarInfo("project/reduced")
        first.type = tarfile.SYMTYPE
        first.linkname = ".."
        second = tarfile.TarInfo("project/escape")
        second.type = tarfile.SYMTYPE
        second.linkname = "reduced/../outside"
        self.tarball({first.name: first, second.name: second})
        with self.assertRaisesRegex(ValueError, "escapes"):
            inspect_project_tarball(self.source, self.sandbox)
        self.assertFalse(self.sandbox.exists())

    def test_protected_paths_and_source_are_never_removed(self):
        self.sandbox.mkdir()
        project = self.sandbox / "project"
        project.mkdir()
        protected = project / "prompt.txt"
        protected.write_text("keep")
        self.tarball({"project/file": "new"})
        with self.assertRaisesRegex(ValueError, "protected"):
            prepare_project(self.source, self.sandbox, protected_paths=[protected])
        self.assertEqual(protected.read_text(), "keep")
        with self.assertRaisesRegex(ValueError, "protected"):
            prepare_project(self.source, self.sandbox, protected_paths=[project])
        with self.assertRaisesRegex(ValueError, "protected"):
            prepare_project(self.source, self.sandbox, protected_paths=[self.sandbox])
        unrelated = self.sandbox / "unrelated.txt"
        unrelated.write_text("keep unrelated")
        with self.assertRaisesRegex(ValueError, "protected"):
            prepare_project(self.source, self.sandbox, protected_paths=[unrelated])
        self.assertEqual(unrelated.read_text(), "keep unrelated")
        with self.assertRaisesRegex(ValueError, "protected"):
            prepare_project(self.source, self.sandbox, protected_paths=[self.sandbox / "future/prompt.txt"])
        with self.assertRaisesRegex(ValueError, "protected"):
            prepare_project(self.source, self.sandbox, protected_paths=[self.root])
        unrelated_directory = self.sandbox / "unrelated-directory"
        unrelated_directory.mkdir()
        nested_source = self.tarball({"project/file": "new"}, unrelated_directory / "initial.tar")
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare_project(nested_source, self.sandbox)
        self.assertTrue(nested_source.is_file())
        local_copy = self.tarball({"project/file": "new"}, self.sandbox / "initial.tar")
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare_project(local_copy, self.sandbox)

    def test_archive_copy_failure_does_not_remove_previous_contents(self):
        self.tarball({"project/file": "new"})
        self.sandbox.mkdir()
        self.tarball({"project/old": "old"}, self.sandbox / self.source.name)
        (self.sandbox / "project").mkdir()
        old_file = self.sandbox / "project/old"
        old_file.write_text("old")
        old_bytes = (self.sandbox / self.source.name).read_bytes()
        original_open = Path.open

        def fail_source_copy(path, mode="r", *args, **kwargs):
            if path == self.source and mode == "rb":
                raise OSError("disk failure")
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", fail_source_copy):
            with self.assertRaisesRegex(OSError, "disk failure"):
                prepare_project(self.source, self.sandbox)
        self.assertEqual(old_file.read_text(), "old")
        self.assertEqual((self.sandbox / self.source.name).read_bytes(), old_bytes)
        self.assertEqual(sorted(path.name for path in self.sandbox.iterdir()), ["project", "project.tar"])

    def test_sandbox_is_empty_before_extraction_and_stays_empty_on_extraction_failure(self):
        self.tarball({"project/file": "new"})
        self.sandbox.mkdir()
        (self.sandbox / "stale.txt").write_text("old")

        def fail_extraction(archive_path, destination, deadline=None):
            self.assertEqual(list(self.sandbox.iterdir()), [])
            self.assertFalse(archive_path.is_relative_to(self.sandbox))
            self.assertEqual(destination, self.sandbox)
            raise OSError("extraction failure")

        with patch("agent_harness.project_setup._extract_staged", side_effect=fail_extraction) as extract:
            with self.assertRaisesRegex(OSError, "extraction failure"):
                prepare_project(self.source, self.sandbox)
        extract.assert_called_once()
        self.assertEqual(list(self.sandbox.iterdir()), [])
        self.assertTrue(self.source.is_file())

    def test_missing_and_truncated_archives_fail_before_cleanup(self):
        with self.assertRaises(FileNotFoundError):
            inspect_project_tarball(self.source, self.sandbox)
        self.sandbox.mkdir()
        stale = self.sandbox / "unrelated.txt"
        stale.write_text("keep on validation failure")
        self.tarball({"project/file": "x" * 4096})
        self.source.write_bytes(self.source.read_bytes()[:600])
        with self.assertRaises(ValueError):
            prepare_project(self.source, self.sandbox)
        self.assertEqual(stale.read_text(), "keep on validation failure")
        self.assertEqual(list(self.sandbox.iterdir()), [stale])

    def test_root_and_home_are_not_sandboxes(self):
        self.tarball({"project/file": "new"})
        for sandbox in (Path("/"), Path.home()):
            with self.subTest(sandbox=sandbox), self.assertRaisesRegex(ValueError, "root or home"):
                inspect_project_tarball(self.source, sandbox)


if __name__ == "__main__":
    unittest.main()
