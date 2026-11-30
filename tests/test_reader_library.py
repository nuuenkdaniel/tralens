from dataclasses import replace
from io import BytesIO
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
import time
import json
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image
from tralens.devui.library import Library
from tralens.devui.server import App, Config, RequestError


class ReaderLibraryTests(unittest.TestCase):
    def test_private_database_and_rollback_journal_on_existing_mount(self):
        path = self.library.path
        with self.library.db() as db:
            db.execute("PRAGMA user_version=17")
        self.library.close()
        path.parent.chmod(0o755)
        path.chmod(0o644)
        self.library = Library(self.app)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with self.library.db() as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 17)
            db.execute("BEGIN IMMEDIATE")
            db.execute("PRAGMA user_version=18")
            journal = path.with_name(path.name + "-journal")
            self.assertEqual(journal.stat().st_mode & 0o777, 0o600)

    def test_rejects_writable_mount_and_linked_library_files(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "mount"
            root.mkdir()
            root.chmod(0o777)
            with self.assertRaisesRegex(ValueError, "library directory"):
                App(Config(root, root, reader_mode=True))
            root.chmod(0o700)
            app = App(Config(root, root, reader_mode=True))
            target = base / "other"
            target.write_bytes(b"private external data")
            target.chmod(0o644)
            for name in ("library.lock", "reader.sqlite3", "reader.sqlite3-journal", "reader.sqlite3-wal", "reader.sqlite3-shm"):
                path = root / name
                for link in (os.symlink, os.link):
                    with self.subTest(name=name, link=link.__name__):
                        path.unlink(missing_ok=True)
                        link(target, path)
                        with self.assertRaises((ValueError, OSError)):
                            Library(app)
                        path.unlink()
                        self.assertEqual(target.read_bytes(), b"private external data")
                        self.assertEqual(target.stat().st_mode & 0o777, 0o644)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.calls = []

        def runner(config, job):
            self.calls.append(job["options"])
            with Image.open(job["image"]) as page:
                output = job["directory"] / "run/rendering"
                output.mkdir(parents=True)
                page.save(output / "composite.png")
            return {"status": "complete"}

        self.app = App(
            Config(root, root, fonts=root / "fonts.json", reader_mode=True),
            runner=runner,
        )
        self.library = Library(self.app)
        self.addCleanup(lambda: self.library.close())
        page = BytesIO()
        Image.new("RGB", (60, 90), "white").save(page, "PNG")
        self.file = ("page.png", page.getvalue())
        self.meta = dict(
            title="Manga",
            chapter="One",
            options={"mode": "render", "translation_model": "gpt-6.2-sol"},
        )

    def finished(self):
        end = time.monotonic() + 8
        while time.monotonic() < end:
            book = self.library.catalog()["books"][0]
            if all(
                p["status"] == "ready" for c in book["chapters"] for p in c["pages"]
            ):
                return book
            time.sleep(0.02)
        self.fail(self.library.catalog())

    def test_storage_backpressure_keeps_queue_and_order_across_restart(self):
        with patch.object(self.app, 'start', side_effect=RequestError("Waiting for storage", 507)) as start:
            self.library.add(self.meta, [self.file, self.file])
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with self.library.db() as db:
                    rows = db.execute("SELECT status,error FROM pages ORDER BY rowid").fetchall()
                if rows[0]["error"]:
                    break
                time.sleep(.02)
            self.assertEqual([tuple(row) for row in rows], [('queued', 'Waiting for storage'), ('queued', None)])
            start.assert_called_once()
            self.library.close()
        self.library = Library(self.app)
        self.finished()
        self.assertEqual(len(self.calls), 2)

    def test_translation_storage_limit_preserves_previous_page_and_releases_transaction(self):
        self.library.add(self.meta, [self.file])
        page = self.finished()["chapters"][0]["pages"][0]["id"]
        previous = self.library.image(page, "translated")
        with self.library.db() as db:
            db.execute("UPDATE pages SET status='running' WHERE id=?", (page,))
        self.app.config = replace(self.app.config, root_storage_bytes=self.library.path.stat().st_size + 1024)
        with self.assertRaisesRegex(RequestError, "storage is full"):
            self.library.finish(page, b"x" * 65536, None)
        self.library.finish(page, None, "Library storage is full.")
        self.assertEqual(self.library.catalog()["books"][0]["chapters"][0]["pages"][0]["status"], "failed")
        self.assertEqual(self.library.image(page, "translated"), previous)

    def test_thumbnail_refreshes_on_new_translation_and_preserves_original(self):
        self.library.add(self.meta, [self.file])
        page = self.finished()["chapters"][0]["pages"][0]["id"]
        original = self.library.thumbnail(page, "original")
        first = self.library.thumbnail(page, "translated")
        with self.library.db() as db:
            db.execute("UPDATE pages SET status='running' WHERE id=?", (page,))
        updated = BytesIO()
        Image.new("RGB", (1000, 1500), "blue").save(updated, "PNG")
        self.library.finish(page, updated.getvalue(), None)
        self.assertNotEqual(first, self.library.thumbnail(page, "translated"))
        with Image.open(BytesIO(self.library.thumbnail(page, "translated")[1])) as thumb:
            self.assertEqual(thumb.size, (299, 448))
        self.assertEqual(self.library.thumbnail(page, "original"), original)
        self.assertEqual(self.library.image(page, "translated")[1], updated.getvalue())

    def test_document_is_served_and_exported_but_comparison_stays_aligned(self):
        self.library.add(self.meta,[self.file])
        book = self.finished()
        page = book['chapters'][0]['pages'][0]['id']
        with self.library.db() as db:
            db.execute("UPDATE pages SET status='running' WHERE id=?",(page,))
        self.library.finish(page,b'aligned',None,document=b'reflow')
        self.assertTrue(self.library.catalog()['books'][0]['chapters'][0]['pages'][0]['reflow'])
        self.assertEqual(self.library.image(page,'translated')[1],b'reflow')
        self.assertEqual(self.library.image(page,'aligned')[1],b'aligned')
        with self.library.archive(book['id'],'translated') as blob, zipfile.ZipFile(blob) as archive:
            self.assertEqual(archive.read(archive.namelist()[0]),b'reflow')
        with self.assertRaises(RequestError):
            self.library.image(page,'aligned',account='another')
        with self.library.db() as db:
            db.execute("UPDATE pages SET status='running' WHERE id=?",(page,))
        self.library.finish(page,b'fits',None)
        self.assertEqual(self.library.image(page,'translated')[1],b'fits')

    def test_chapters_pages_position_download_and_restart(self):
        first = self.library.add(self.meta, [self.file, self.file])
        self.library.add(
            {**self.meta, **{"book": first["book"], "chapter": "Two"}}, [self.file]
        )
        book = self.finished()
        self.assertEqual([len(c["pages"]) for c in book["chapters"]], [2, 1])
        self.assertTrue(
            all(c["translation_model"] == "gpt-6.2-sol" for c in self.calls)
        )
        info = self.library.translation_info(book["id"], "owner")
        first_group, = info[0]["groups"]
        self.assertEqual((first_group["first"], first_group["last"]), (1, 2))
        self.assertEqual(first_group["settings"]["translation_model"], "gpt-6.2-sol")
        with self.assertRaises(RequestError) as denied:
            self.library.translation_info(book["id"], "another-account")
        self.assertEqual(denied.exception.status, 404)
        p = book["chapters"][1]["pages"][0]
        self.library.change("position", dict(book=book["id"], page=p["id"]))
        self.library.close()
        self.library = Library(self.app)
        self.assertEqual(self.library.catalog()["books"][0]["position"], p["id"])
        self.assertEqual(self.library.image(p["id"], "original")[1], self.file[1])
        with (
            self.library.archive(book["id"], "both") as file,
            zipfile.ZipFile(file) as z,
        ):
            self.assertEqual(len(z.namelist()), 6)
            self.assertIn("translated/chapter-002/page-0001.png", z.namelist())
        self.library.change(
            "retry",
            dict(
                book=book["id"],
                page=p["id"],
                options={"mode": "render", "translation_model": "local"},
            ),
        )
        self.finished()
        self.assertEqual(self.calls[-1]["translation_model"], "local")
        group = self.library.translation_info(book["id"], "owner")[1]["groups"][0]
        self.assertEqual(group["settings"]["local_model"], self.app.config.model)
        self.assertEqual(group["settings"]["source_language"], "ja")
        with self.library.db() as db:
            db.execute("UPDATE pages SET status='running',options='{}' WHERE id=?", (p["id"],))
        self.library.finish(p["id"], None, "Retry failed")
        self.assertEqual(self.library.translation_info(book["id"], "owner")[1]["groups"][0], group)
        self.library.change("delete", dict(book=book["id"]))
        self.assertEqual(self.library.catalog()["books"], [])

    def test_translation_info_migrates_only_known_successful_settings(self):
        self.library.add(self.meta, [self.file, self.file])
        book = self.finished()
        page = book["chapters"][0]["pages"][1]["id"]
        self.library.close()
        with self.library.db() as db:
            db.execute("ALTER TABLE pages DROP COLUMN translated_with")
            db.execute("UPDATE pages SET status='failed',options='{}' WHERE id=?", (page,))
        self.library = Library(self.app)
        first, second = self.library.translation_info(book["id"], "owner")[0]["groups"]
        self.assertEqual(first["settings"]["translation_model"], "gpt-6.2-sol")
        self.assertIsNone(first["settings"]["source_language"])
        self.assertTrue(second["ready"])
        self.assertIsNone(second["settings"])

    def test_chapter_language_is_cached_and_can_be_overridden(self):
        added = self.library.add(self.meta, [self.file, self.file])
        chapter = self.finished()["chapters"][0]
        self.assertEqual((chapter["source_language"], chapter["detected_language"]), ("auto", "ja"))
        self.assertTrue(chapter["language_uncertain"])  # The test pages are blank.
        duration = chapter["detection_seconds"]
        self.assertGreater(duration, 0)
        change = {**added, "source_language": "ko"}
        with self.assertRaises(RequestError):
            self.library.change("chapter-language", change, "another-account")
        self.library.change("chapter-language", change)
        self.finished()
        self.assertEqual([call["source_language"] for call in self.calls], ["ja", "ja", "ko", "ko"])
        self.library.change("chapter-language", {**change, "source_language": "auto"})
        chapter = self.finished()["chapters"][0]
        self.assertEqual(chapter["detection_seconds"], duration)
        self.assertEqual(self.calls[-1]["source_language"], "ja")
        with self.assertRaises(RequestError):
            self.library.change("chapter-language", {**change, "source_language": "xx"})

    def test_explicit_chinese_skips_detection(self):
        self.library.add({**self.meta, "source_language": "zh"}, [self.file])
        chapter = self.finished()["chapters"][0]
        self.assertIsNone(chapter["detection_seconds"])
        self.assertEqual(self.calls[-1]["source_language"], "zh")

    def test_manga_language_is_shared_across_imports_retries_and_restart(self):
        with patch("tralens.devui.library.subprocess.run", wraps=subprocess.run) as probe:
            first = self.library.add(self.meta, [self.file, self.file])
            self.finished()
            self.library.close()
            self.library = Library(self.app)
            another = {**self.meta, "book": first["book"], "chapter": "Two"}
            second = self.library.add(another, [self.file])
            self.finished()
            self.library.add({**another, "chapter": "Extra", "source_language": "ko"}, [self.file])
            self.finished()
            self.library.change("retry", {**second, "options": self.meta["options"]})
            self.finished()
            change = {"book": first["book"], "source_language": "zh"}
            with self.assertRaises(RequestError):
                self.library.change("book-language", change, "another-account")
            before = len(self.calls)
            self.library.change("book-language", change)
            self.finished()
            self.assertEqual([x["source_language"] for x in self.calls[before:]], ["zh"] * 3)
            self.library.change("book-language", {**change, "source_language": "auto"})
            book = self.finished()
            self.assertEqual(book["detected_language"], "ja")
            self.assertEqual([c["source_language"] for c in book["chapters"]], ["auto", "auto", "ko"])
            before = len(self.calls)
            self.library.change("book-language", {**change, "source_language": "ja"})
            book = self.finished()
            self.assertEqual(book["source_language"], "ja")
            self.assertEqual(len(self.calls), before)
            self.assertEqual(probe.call_count, 1)

    def test_first_manual_selection_is_the_manga_default(self):
        first = self.library.add({**self.meta, "source_language": "ko"}, [self.file])
        self.finished()
        self.library.add({**self.meta, "book": first["book"]}, [self.file])
        book = self.finished()
        self.assertEqual(book["source_language"], "ko")
        self.assertIsNone(book["detection_seconds"])
        self.assertEqual([x["source_language"] for x in self.calls], ["ko", "ko"])

    def test_migration_reuses_chapter_detection_and_preserves_mixed_languages(self):
        first = self.library.add(self.meta, [self.file])
        self.finished()
        second = self.library.add({**self.meta, "book": first["book"]}, [self.file])
        self.finished()
        self.library.close()
        with self.library.db() as db:
            for column in ("source_language", "detected_language", "detection_seconds", "language_uncertain"):
                db.execute(f"ALTER TABLE books DROP COLUMN {column}")
            for item, language in ((first, "zh"), (second, "ko")):
                db.execute("UPDATE chapters SET detected_language=?,language_uncertain=0,detection_seconds=3 WHERE id=?",
                           (language, item["chapter"]))
        self.library = Library(self.app)
        self.library.add({**self.meta, "book": first["book"]}, [self.file])
        book = self.finished()
        self.assertEqual(book["detected_language"], "zh")
        self.assertEqual([c["source_language"] for c in book["chapters"]], ["auto", "ko", "auto"])
        self.assertEqual(self.calls[-1]["source_language"], "zh")
        self.assertEqual(len(self.calls), 3)

    def test_archive_name_uses_current_title_and_fits_android_downloads(self):
        added = self.library.add(self.meta, [self.file])
        book = added["book"]
        self.library.change("rename", {"book": book, "title": "夜空 / Manga"})
        self.assertEqual(self.library.archive_name(book, "both"), "夜空 _ Manga-both.zip")
        self.library.change("rename", {"book": book, "title": "夜" * 180})
        self.assertLessEqual(len(self.library.archive_name(book, "translated").encode()), 255)

    def test_lost_import_response_can_be_retried_once_per_account(self):
        key = "23" * 16
        meta = dict(self.meta, import_id=key, options={"mode": "render", "translation_model": "local"})
        self.assertIsNone(self.library.import_result("owner", key))
        with self.assertRaises(RequestError):
            self.library.add(meta, [("bad.pdf", b"%PDF-broken")])
        self.assertIsNone(self.library.import_result("owner", key))
        receipt = self.library.add(meta, [self.file])
        self.assertEqual(self.library.add(meta, [self.file]), receipt)
        self.assertEqual(self.library.import_result("owner", key), receipt)
        self.assertIsNone(self.library.import_result("second", key))
        second = self.library.add(meta, [self.file], "second")
        self.assertNotEqual(second, receipt)
        self.assertEqual(len(self.library.catalog()["books"]), 1)
        self.assertEqual(len(self.library.catalog()["books"][0]["chapters"]), 1)

    def test_pdf_document_order_and_webp_original(self):
        pdf, webp = BytesIO(), BytesIO()
        red = Image.new("RGB", (60, 90), "red")
        blue = Image.new("RGB", (100, 50), "blue")
        red.save(pdf, format="PDF", save_all=True, append_images=[blue])
        Image.new("RGBA", (12, 16), (0, 0, 0, 0)).save(webp, format="WEBP")
        self.library.add(self.meta, [("chapter.pdf", pdf.getvalue()), ("extra.webp", webp.getvalue())])
        book = self.finished()
        pages = book["chapters"][0]["pages"]
        self.assertEqual([p["name"] for p in pages], ["chapter-001.png", "chapter-002.png", "extra.webp"])
        for page, channel in zip(pages, (0, 2)):
            mime, content = self.library.image(page["id"], "original")
            self.assertEqual(mime, "image/png")
            with Image.open(BytesIO(content)) as im:
                self.assertGreater(im.getpixel((10, 10))[channel], 240)
                self.assertEqual(max(im.size), 2000)
        self.assertEqual(self.library.image(pages[2]["id"], "original"), ("image/webp", webp.getvalue()))
        with Image.open(BytesIO(self.library.image(pages[2]["id"], "translated")[1])) as converted:
            self.assertEqual(converted.getpixel((0, 0)), (255, 255, 255))
        with self.library.archive(book["id"], "original") as file, zipfile.ZipFile(file) as z:
            self.assertEqual(z.read("original/chapter-001/page-0003.webp"), webp.getvalue())

    def test_maintenance_pause_survives_restart_and_resumes_queued_page(self):
        marker = self.app.root / "queue.paused"
        self.library.close()
        marker.touch()
        self.library = Library(self.app)
        self.library.add(self.meta, [self.file])
        self.library.close()
        self.library = Library(self.app)
        with self.library.db() as db:
            self.assertEqual(db.execute("SELECT status FROM pages").fetchone()[0], "queued")
        self.assertEqual(self.calls, [])
        marker.unlink()
        self.finished()
        self.assertEqual(len(self.calls), 1)

    def test_queue_uses_worker_order_and_only_includes_this_accounts_pending_chapters(self):
        self.library.stopped.set()
        self.library.wake.set()
        self.library.thread.join(5)
        first = self.library.add(self.meta, [self.file])
        second = self.library.add(self.meta, [self.file])
        later = self.library.add(dict(self.meta, book=first["book"]), [self.file, self.file])
        other = self.library.add(dict(self.meta, options={"mode": "render"}), [self.file], account="guest")
        self.assertEqual(self.library.catalog()["queue"], [first["chapter"], second["chapter"], later["chapter"]])
        with self.library.db() as db:
            db.execute("UPDATE pages SET status='ready' WHERE chapter=?", (first["chapter"],))
            db.execute("UPDATE pages SET status='running' WHERE chapter=?", (second["chapter"],))
            db.execute("UPDATE pages SET status='waiting' WHERE chapter=?", (later["chapter"],))
        self.assertEqual(self.library.catalog()["queue"], [second["chapter"], later["chapter"]])
        self.assertEqual(self.library.catalog("guest")["queue"], [other["chapter"]])

    def test_archives_use_natural_path_order_and_ignore_metadata(self):
        stream = BytesIO()
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in ("Ch10/Page1.PNG", "__MACOSX/._page.png", "Ch2/Page10.png",
                         "ComicInfo.xml", "Ch2/Page2.png", ".extras/cover.png"):
                archive.writestr(path, self.file[1])
        for extension in ("cbz", "zip"):
            self.library.add(self.meta, [("chapter." + extension, stream.getvalue())])
            book = self.finished()
            self.assertEqual([p["name"] for p in book["chapters"][0]["pages"]],
                             ["Page2.png", "Page10.png", "Page1.PNG"])
            self.library.change("delete", {"book":book["id"]})

    def test_partial_job_with_composite_is_readable_without_warning(self):
        runner = self.app.runner
        def partial(config, job):
            runner(config, job)
            return {"status": "partial"}
        self.app.runner = partial
        self.library.add(self.meta, [self.file])
        page = self.finished()["chapters"][0]["pages"][0]
        self.assertTrue(page["ready"])
        self.assertIsNone(page["error"])

    def test_malformed_pdf_rolls_back_mixed_import(self):
        with self.assertRaises(RequestError):
            self.library.add(self.meta, [self.file, ("bad.pdf", b"%PDF-broken")])
        self.assertEqual(self.library.catalog()["books"], [])

    def test_invalid_import_rolls_back_and_unconfigured_model_rejected(self):
        with self.assertRaises(RequestError):
            self.library.add(self.meta, [self.file, ("bad.jpg", b"bad")])
        with self.assertRaises(RequestError):
            self.library.add(
                {
                    **self.meta,
                    "options": {"mode": "render", "reconstruction_policy": "sdxl"},
                },
                [self.file],
            )
        self.assertFalse(self.library.catalog()["books"])

    def test_phone_transcript_survives_failed_retry(self):
        runner = self.app.runner
        def with_reading(config, job):
            result = runner(config, job)
            run = job['directory'] / 'run'
            (run / 'preview').mkdir()
            raw = dict(source_id=1, polygon=[[1, 2], [8, 2], [8, 9]])
            (run / 'preview/preview.json').write_text(json.dumps({'ocr': {'raw_detections': [[raw]]}}))
            unit = dict(binding=dict(text="Hello!", member_ids=[1]), status='automatic_composed',
                        layout={'size': 20}, display_status='clean')
            (run / 'rendering/manifest.json').write_text(json.dumps({'units':[unit], 'source':{'size':[1000,1500]}}))
            return result
        self.app.runner = with_reading
        self.library.add(self.meta, [self.file])
        b = self.finished()
        p = b['chapters'][0]['pages'][0]
        self.assertEqual(p['reading_width'], 600)
        self.assertEqual(self.library.transcript(p['id']), [dict(text='Hello!', box=[1, 2, 8, 9])])
        self.app.runner = lambda *_: {'status': 'failed', 'error': {'message': 'provider unavailable'}}
        self.library.change('retry', dict(book=b['id'], page=p['id'], options=self.meta['options']))
        for _ in range(100):
            page = self.library.catalog()['books'][0]['chapters'][0]['pages'][0]
            if page['status'] == 'failed':
                break
            time.sleep(.02)
        self.assertEqual(page['status'], 'failed')
        self.assertTrue(page['ready'])
        self.assertEqual(self.library.transcript(p['id'])[0]['text'], 'Hello!')

    def test_fenced_local_page_waits_while_frontier_page_completes(self):
        from tralens.scheduling import remote_state_path
        from unittest.mock import patch
        with patch.dict('os.environ', TRALENS_STATE_ROOT=str(self.app.root / 'state')):
            # Start a new worker so its provider state is isolated for this test.
            self.library.close()
            fence = remote_state_path(self.app.config.endpoint)
            fence.write_text('{}')
            self.library = Library(self.app)
            local = self.library.add({**self.meta, 'options':{'mode':'render'}}, [self.file])
            self.library.add(self.meta, [self.file])
            for _ in range(150):
                pages = [b['chapters'][0]['pages'][0] for b in self.library.catalog()['books']]
                if [p['status'] for p in pages] == ['waiting','ready']:
                    break
                time.sleep(.02)
            self.assertEqual([p['status'] for p in pages], ['waiting','ready'])
            self.assertEqual(len(self.calls), 1)
            self.library.change('skip', dict(book=local['book'], page=pages[0]['id']))
            self.assertTrue(fence.exists())
            self.assertEqual(self.library.catalog()['books'][0]['chapters'][0]['pages'][0]['status'], 'skipped')

    def test_library_has_one_worker_owner(self):
        with self.assertRaisesRegex(RuntimeError, "already owns"):
            Library(self.app)
