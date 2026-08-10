# Copyright (c) 2026 QNga07
# Licensed under the MIT License. See LICENSE file in the project root.
"""
Test cho AcademicScheduler - chạy: python test_scheduler.py
(không cần cài pytest, dùng unittest có sẵn trong Python)
"""
import json
import unittest

from scheduler import AcademicScheduler


def load_cntt_curriculum():
    with open("data/curriculum_ictu.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["majors"]["CNTT"]["courses"]


class TestAcademicSchedulerBasics(unittest.TestCase):
    """Các kiểm tra cơ bản về cấu trúc dữ liệu và khởi tạo."""

    @classmethod
    def setUpClass(cls):
        cls.curriculum_data = load_cntt_curriculum()

    def test_curriculum_loads_and_has_courses(self):
        self.assertGreater(len(self.curriculum_data), 0)

    def test_all_course_codes_unique(self):
        codes = [c["code"] for c in self.curriculum_data]
        self.assertEqual(len(codes), len(set(codes)), "Có mã môn bị trùng trong curriculum")

    def test_scheduler_initializes(self):
        scheduler = AcademicScheduler(self.curriculum_data)
        self.assertEqual(len(scheduler.curriculum), len(self.curriculum_data))

    def test_elective_groups_detected(self):
        scheduler = AcademicScheduler(self.curriculum_data)
        # Theo curriculum_ictu.json phải có đúng 3 nhóm tự chọn: TC1, TC2, TC3
        self.assertEqual(set(scheduler.elective_groups.keys()), {"TC1", "TC2", "TC3"})
        for group, codes in scheduler.elective_groups.items():
            self.assertEqual(len(codes), 2, f"Nhóm {group} phải có đúng 2 lựa chọn")


class TestNormalStudent(unittest.TestCase):
    """Sinh viên học lực bình thường (GPA >= 2.0), chưa từng bị cảnh báo."""

    @classmethod
    def setUpClass(cls):
        cls.curriculum_data = load_cntt_curriculum()

    def setUp(self):
        self.scheduler = AcademicScheduler(self.curriculum_data)

    def test_credit_limit_is_regular_range(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1", "CNTT.M10", "CNTT.M11", "CNTT.M13"],
            failed_courses=[],
            improvement_courses=[],
            current_semester=2,
            gpa=2.8,
            warning_level=0,
        )
        applied = result["academic_status"]["credit_limits_applied"]
        self.assertEqual(applied, {"min": 15, "max": 25})

    def test_no_semester_exceeds_max_credits(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=[], failed_courses=[], improvement_courses=[],
            current_semester=1, gpa=3.0, warning_level=0,
        )
        for sem in result["roadmap"]:
            self.assertLessEqual(sem["total_credits"], 25)

    def test_not_at_risk_of_dismissal(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1"], failed_courses=[], improvement_courses=[],
            current_semester=2, gpa=3.0, warning_level=0,
        )
        self.assertFalse(result["academic_status"]["at_risk_of_dismissal"])

    def test_course_not_scheduled_before_its_suggested_semester(self):
        """Môn có suggested_semester=10 không được xếp khi target kỳ mới là 2."""
        result = self.scheduler.generate_roadmap(
            passed_courses=[], failed_courses=[], improvement_courses=[],
            current_semester=1, gpa=3.0, warning_level=0, max_semesters=1,
        )
        first_semester_codes = {c["code"] for c in result["roadmap"][0]["courses"]}
        # M35 (Bảo mật hệ thống máy tính và mạng) có suggested_semester=10
        self.assertNotIn("CNTT.M35", first_semester_codes)


class TestWeakStudent(unittest.TestCase):
    """Sinh viên học lực yếu (GPA tích lũy < 2.0) -> trần tín chỉ giảm theo Điều 8.3.a."""

    @classmethod
    def setUpClass(cls):
        cls.curriculum_data = load_cntt_curriculum()

    def setUp(self):
        self.scheduler = AcademicScheduler(self.curriculum_data)

    def test_credit_limit_is_weak_range(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1"], failed_courses=["CNTT.M2", "CNTT.M10"],
            improvement_courses=[], current_semester=2, gpa=1.5, warning_level=0,
        )
        applied = result["academic_status"]["credit_limits_applied"]
        self.assertEqual(applied, {"min": 10, "max": 14})

    def test_no_semester_exceeds_weak_max_credits(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=[], failed_courses=[], improvement_courses=[],
            current_semester=1, gpa=1.8, warning_level=0,
        )
        for sem in result["roadmap"]:
            self.assertLessEqual(sem["total_credits"], 14)


class TestFailedAndImprovementCourses(unittest.TestCase):
    """Môn học lại phải được ưu tiên xếp sớm; môn cải thiện chỉ xếp khi còn chỗ."""

    @classmethod
    def setUpClass(cls):
        cls.curriculum_data = load_cntt_curriculum()

    def setUp(self):
        self.scheduler = AcademicScheduler(self.curriculum_data)

    def test_failed_course_appears_in_first_eligible_semester(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1", "CNTT.M2", "CNTT.M10", "CNTT.M11", "CNTT.M13"],
            failed_courses=["CNTT.M12"],  # Vật lý, suggested_semester = 2
            improvement_courses=[],
            current_semester=2, gpa=2.5, warning_level=0, max_semesters=1,
        )
        first_semester = result["roadmap"][0]
        codes_and_retake = {c["code"]: c["is_retake"] for c in first_semester["courses"]}
        self.assertIn("CNTT.M12", codes_and_retake)
        self.assertTrue(codes_and_retake["CNTT.M12"])

    def test_improvement_course_requires_already_passed(self):
        """improvement_courses không nằm trong passed_courses -> bị bỏ qua, không lỗi."""
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1"], failed_courses=[],
            improvement_courses=["CNTT.M99_KHONG_TON_TAI"],
            current_semester=1, gpa=3.0, warning_level=0, max_semesters=1,
        )
        flagged_improvement = [
            c for sem in result["roadmap"] for c in sem["courses"] if c["is_improvement"]
        ]
        self.assertEqual(flagged_improvement, [])

    def test_valid_improvement_course_can_be_scheduled(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1", "CNTT.M10", "CNTT.M11", "CNTT.M13"],
            failed_courses=[],
            improvement_courses=["CNTT.M1"],  # đã đạt Ngoại ngữ 1, muốn học cải thiện
            current_semester=2, gpa=3.0, warning_level=0, max_semesters=1,
        )
        first_semester_codes = {c["code"] for c in result["roadmap"][0]["courses"]}
        self.assertIn("CNTT.M1", first_semester_codes)


class TestElectiveGroups(unittest.TestCase):
    """Đạt 1 môn trong nhóm tự chọn -> không xếp thêm môn còn lại trong nhóm đó."""

    @classmethod
    def setUpClass(cls):
        cls.curriculum_data = load_cntt_curriculum()

    def setUp(self):
        self.scheduler = AcademicScheduler(self.curriculum_data)

    def test_passed_elective_removes_sibling_from_remaining(self):
        # CNTT.M49 và CNTT.M50 cùng nhóm TC1; sinh viên đã đạt M49
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M49"], failed_courses=[], improvement_courses=[],
            current_semester=1, gpa=3.0, warning_level=0,
        )
        all_scheduled = {c["code"] for sem in result["roadmap"] for c in sem["courses"]}
        self.assertNotIn("CNTT.M50", all_scheduled)
        self.assertNotIn("CNTT.M50", result["unschedulable"])

    def test_only_one_elective_per_group_gets_scheduled(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=[], failed_courses=[], improvement_courses=[],
            current_semester=1, gpa=3.0, warning_level=0,
        )
        all_scheduled = [c["code"] for sem in result["roadmap"] for c in sem["courses"]]
        for group, codes in self.scheduler.elective_groups.items():
            scheduled_in_group = [c for c in all_scheduled if c in codes]
            self.assertLessEqual(
                len(scheduled_in_group), 1,
                f"Nhóm tự chọn {group} bị xếp nhiều hơn 1 môn: {scheduled_in_group}",
            )


class TestAcademicWarning(unittest.TestCase):
    """Cảnh báo học tập / nguy cơ buộc thôi học theo Điều 12."""

    @classmethod
    def setUpClass(cls):
        cls.curriculum_data = load_cntt_curriculum()

    def setUp(self):
        self.scheduler = AcademicScheduler(self.curriculum_data)

    def test_low_gpa_year1_triggers_warning(self):
        # Năm 1 (chưa tích lũy đủ 31TC), GPA 1.0 < ngưỡng 1.20 -> cảnh báo
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1"], failed_courses=[], improvement_courses=[],
            current_semester=2, gpa=1.0, warning_level=0,
        )
        status = result["academic_status"]
        self.assertTrue(status["is_at_warning"])
        self.assertEqual(status["year_of_study"], 1)

    def test_third_consecutive_warning_flags_dismissal_risk(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1"], failed_courses=[], improvement_courses=[],
            current_semester=2, gpa=1.0, warning_level=2,  # đã cảnh báo 2 lần trước đó
        )
        self.assertTrue(result["academic_status"]["at_risk_of_dismissal"])

    def test_good_gpa_does_not_trigger_warning(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=["CNTT.M1"], failed_courses=[], improvement_courses=[],
            current_semester=2, gpa=3.5, warning_level=0,
        )
        self.assertFalse(result["academic_status"]["is_at_warning"])

    def test_excessive_debt_credits_triggers_warning(self):
        # Nợ đọng nhiều môn (> 24 tín chỉ) dù GPA tạm ổn vẫn phải cảnh báo (Điều 12.1.a)
        many_failed = [c["code"] for c in self.curriculum_data if c.get("credits")][:10]
        result = self.scheduler.generate_roadmap(
            passed_courses=[], failed_courses=many_failed, improvement_courses=[],
            current_semester=3, gpa=2.2, warning_level=0,
        )
        self.assertTrue(result["academic_status"]["is_at_warning"])


class TestUnschedulableAndEdgeCases(unittest.TestCase):
    """Trường hợp biên: đã học hết chương trình, kỳ hiện tại quá lớn, dữ liệu rỗng."""

    @classmethod
    def setUpClass(cls):
        cls.curriculum_data = load_cntt_curriculum()

    def setUp(self):
        self.scheduler = AcademicScheduler(self.curriculum_data)

    def test_all_courses_passed_returns_empty_roadmap(self):
        all_codes = [c["code"] for c in self.curriculum_data]
        result = self.scheduler.generate_roadmap(
            passed_courses=all_codes, failed_courses=[], improvement_courses=[],
            current_semester=16, gpa=3.2, warning_level=0,
        )
        self.assertEqual(result["roadmap"], [])
        self.assertEqual(result["unschedulable"], [])

    def test_suggest_next_semester_matches_first_roadmap_entry(self):
        common_args = dict(
            passed_courses=["CNTT.M1"], failed_courses=[], improvement_courses=[],
            current_semester=2, gpa=2.8, warning_level=0,
        )
        roadmap_result = self.scheduler.generate_roadmap(**common_args, max_semesters=1)
        next_sem_result = self.scheduler.suggest_next_semester(**common_args)
        self.assertEqual(
            next_sem_result["next_semester"]["courses"],
            roadmap_result["roadmap"][0]["courses"],
        )

    def test_max_semesters_limit_is_respected(self):
        result = self.scheduler.generate_roadmap(
            passed_courses=[], failed_courses=[], improvement_courses=[],
            current_semester=1, gpa=3.0, warning_level=0, max_semesters=2,
        )
        self.assertLessEqual(len(result["roadmap"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)