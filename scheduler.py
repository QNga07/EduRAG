# Copyright (c) 2026 QNga07
# Licensed under the MIT License. See LICENSE file in the project root.
from typing import List, Dict, Any, Set, Optional


class AcademicScheduler:
    """
    Lập lộ trình đăng ký môn học nhiều kỳ (hoặc gợi ý riêng kỳ tới) cho một
    sinh viên, dựa trên chương trình khung và tình trạng học tập của họ.
    """

    # ------------------------------------------------------------------
    # Cấu hình / hằng số (xem cảnh báo ở docstring đầu file)
    # ------------------------------------------------------------------

    # Trần tín chỉ theo học lực (dựa trên GPA hệ 4).
    # GPA < GPA_WEAK_THRESHOLD  -> học lực yếu -> trần thấp hơn.
    GPA_WEAK_THRESHOLD = 2.0
    CREDIT_LIMITS_NORMAL = {"min": 15, "max": 25}
    CREDIT_LIMITS_WEAK = {"min": 10, "max": 14}

    # Ngưỡng GPA (hệ 4) để bị cảnh báo học vụ, theo năm học (year_of_study).
    # Năm không có trong bảng -> dùng WARNING_GPA_THRESHOLD_DEFAULT.
    WARNING_GPA_THRESHOLDS = {1: 1.20, 2: 1.40}
    WARNING_GPA_THRESHOLD_DEFAULT = 1.60

    # Nợ đọng quá số tín chỉ này (tổng tín chỉ các môn đang trượt) -> cảnh báo.
    DEBT_CREDITS_WARNING_THRESHOLD = 24

    # Số lần cảnh báo liên tiếp (tính cả lần này) để coi là nguy cơ buộc thôi học.
    DISMISSAL_WARNING_COUNT = 3

    # Số học kỳ chính quy trong một năm học (dùng để suy ra year_of_study).
    SEMESTERS_PER_YEAR = 2

    # Trọng số dùng khi tính priority score cho môn "phải học" (không phải cải thiện).
    WEIGHT_DEPENDENTS = 10
    WEIGHT_RETAKE_BONUS = 6
    WEIGHT_CREDIT_TIEBREAK = 0.1

    def __init__(self, curriculum_data: List[Dict[str, Any]]):
        """
        :param curriculum_data: danh sách môn học của MỘT ngành, mỗi phần tử:
            {
                "code": "CNTT.M14",
                "name": "Nhập môn lập trình",
                "credits": 4,
                "prerequisites": [],
                "suggested_semester": 2,
                "is_elective": false,
                "elective_group": null,     # VD "TC1" nếu is_elective=true
                "elective_pick": null,       # VD 1 (chọn 1 trong nhóm)
                ...
            }
        """
        self.curriculum: Dict[str, Dict[str, Any]] = {
            course["code"]: course for course in curriculum_data
        }

        # elective_groups: {"TC1": ["CNTT.M49", "CNTT.M50"], ...}
        self.elective_groups: Dict[str, List[str]] = {}
        for course in curriculum_data:
            group = course.get("elective_group")
            if course.get("is_elective") and group:
                self.elective_groups.setdefault(group, []).append(course["code"])

    # ==================================================================
    # HÀM CÔNG KHAI CHÍNH
    # ==================================================================
    def generate_roadmap(
        self,
        passed_courses: List[str],
        failed_courses: List[str],
        improvement_courses: List[str],
        current_semester: int,
        gpa: Optional[float],
        warning_level: int,
        max_credits_per_semester: Optional[int] = None,
        max_semesters: int = 20,
    ) -> Dict[str, Any]:
        """
        Sinh lộ trình đăng ký môn học từ kỳ `current_semester` trở đi.

        :param passed_courses: mã các môn đã đạt (kể cả điểm cũ, không cần điểm số).
        :param failed_courses: mã các môn đang trượt / cần học lại.
        :param improvement_courses: mã các môn ĐÃ ĐẠT nhưng muốn học cải thiện điểm.
            Môn không nằm trong passed_courses (hoặc không tồn tại trong khung)
            sẽ bị bỏ qua âm thầm, không báo lỗi.
        :param current_semester: kỳ học sắp tới cần lập lịch (kỳ 1 = năm 1 học kỳ 1).
        :param gpa: điểm trung bình tích lũy hệ 4 hiện tại của sinh viên.
        :param warning_level: số lần đã bị cảnh báo học vụ LIÊN TIẾP trước đó
            (0 nếu chưa từng / không còn liên tiếp).
        :param max_credits_per_semester: nếu muốn ép trần tín chỉ thủ công thay
            vì để hệ thống tự suy ra theo GPA.
        :param max_semesters: số kỳ tối đa được lập lịch trong lần gọi này.

        :return: {
            "roadmap": [
                {
                    "semester": int,
                    "courses": [
                        {"code":.., "name":.., "credits":.., "is_retake": bool,
                         "is_improvement": bool},
                        ...
                    ],
                    "total_credits": int,
                },
                ...
            ],
            "unschedulable": [code, ...],   # môn không thể xếp được trong giới hạn max_semesters
            "academic_status": {
                "year_of_study": int,
                "gpa": float | None,
                "is_at_warning": bool,
                "warning_count": int,           # số lần cảnh báo liên tiếp SAU kỳ này
                "at_risk_of_dismissal": bool,
                "credit_limits_applied": {"min": int, "max": int},
                "debt_credits": int,
            },
        }
        """
        all_codes = set(self.curriculum.keys())

        passed_set: Set[str] = set(passed_courses) & all_codes
        failed_set: Set[str] = set(failed_courses) & all_codes

        # Môn cải thiện: chỉ hợp lệ nếu tồn tại trong khung VÀ đã có trong passed_set.
        pending_improvement: Set[str] = (
            set(improvement_courses) & all_codes & passed_set
        )

        remaining_codes: Set[str] = all_codes - passed_set
        # Nếu sinh viên đã đạt 1 môn trong 1 nhóm tự chọn, các môn còn lại trong
        # nhóm đó không cần (và không nên) xếp nữa -> loại hẳn khỏi remaining,
        # để không rơi vào danh sách "unschedulable" một cách sai lệch.
        remaining_codes = self._strip_resolved_elective_siblings(remaining_codes, passed_set)

        credit_limits = self._credit_limits_for_gpa(gpa)
        max_credits = max_credits_per_semester or credit_limits["max"]

        working_passed: Set[str] = set(passed_set)
        roadmap: List[Dict[str, Any]] = []
        semester_number = current_semester

        while remaining_codes and len(roadmap) < max_semesters:
            eligible = [
                c for c in remaining_codes
                if self._is_eligible(c, working_passed, semester_number)
            ]
            if not eligible:
                # Không còn môn nào đủ điều kiện: tiên quyết bị kẹt vòng lặp,
                # hoặc chưa tới kỳ gợi ý của các môn còn lại.
                break

            dependents_count = self._calculate_dependents(remaining_codes)
            eligible_sorted = sorted(
                eligible,
                key=lambda c: (-self._priority_score(c, dependents_count, failed_set), c),
            )

            eligible_improvement = [c for c in pending_improvement]
            eligible_improvement_sorted = sorted(
                eligible_improvement,
                key=lambda c: (-self._priority_score(c, {}, set()), c),
            )

            # Môn "phải học" luôn được ưu tiên xếp trước; môn cải thiện chỉ
            # được thêm vào nếu học kỳ còn chỗ trống (đứng cuối danh sách).
            candidates = [(c, False) for c in eligible_sorted] + [
                (c, True) for c in eligible_improvement_sorted
            ]

            selected, selected_improvement = self._pack_semester(candidates, max_credits)

            if not selected and not selected_improvement:
                # Có môn đủ điều kiện nhưng tín chỉ của nó vượt trần một kỳ.
                # Vẫn phải xếp riêng để tránh kẹt vô hạn.
                selected = [eligible_sorted[0]]

            courses_detail = self._build_courses_detail(selected, selected_improvement, failed_set)
            total_credits = sum(c["credits"] for c in courses_detail)

            roadmap.append(
                {
                    "semester": semester_number,
                    "courses": courses_detail,
                    "total_credits": total_credits,
                }
            )

            working_passed |= set(selected) | set(selected_improvement)
            remaining_codes -= set(selected)
            pending_improvement -= set(selected_improvement)
            remaining_codes = self._strip_resolved_elective_siblings(remaining_codes, working_passed)

            semester_number += 1

        academic_status = self._compute_academic_status(
            current_semester=current_semester,
            gpa=gpa,
            warning_level=warning_level,
            failed_set=failed_set,
            credit_limits=credit_limits,
        )

        return {
            "roadmap": roadmap,
            "unschedulable": sorted(remaining_codes),
            "academic_status": academic_status,
        }

    def suggest_next_semester(
        self,
        passed_courses: List[str],
        failed_courses: List[str],
        improvement_courses: List[str],
        current_semester: int,
        gpa: Optional[float],
        warning_level: int,
        max_credits_per_semester: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Chỉ gợi ý danh sách môn nên đăng ký cho học kỳ SẮP TỚI (tận dụng
        generate_roadmap với max_semesters=1).

        :return: {
            "next_semester": {"semester":.., "courses":[...], "total_credits":..},
            "academic_status": {...},
            "unschedulable": [...],
        }
        """
        result = self.generate_roadmap(
            passed_courses=passed_courses,
            failed_courses=failed_courses,
            improvement_courses=improvement_courses,
            current_semester=current_semester,
            gpa=gpa,
            warning_level=warning_level,
            max_credits_per_semester=max_credits_per_semester,
            max_semesters=1,
        )
        next_semester = (
            result["roadmap"][0]
            if result["roadmap"]
            else {"semester": current_semester, "courses": [], "total_credits": 0}
        )
        return {
            "next_semester": next_semester,
            "academic_status": result["academic_status"],
            "unschedulable": result["unschedulable"],
        }

    # ==================================================================
    # NHÓM TỰ CHỌN
    # ==================================================================
    def _strip_resolved_elective_siblings(
        self, remaining_codes: Set[str], resolved_set: Set[str]
    ) -> Set[str]:
        """
        Nếu 1 nhóm tự chọn đã có ít nhất 1 môn nằm trong resolved_set (đã đạt
        hoặc vừa được xếp lịch), loại toàn bộ các môn còn lại của nhóm đó ra
        khỏi remaining_codes vĩnh viễn (không xếp thêm, không tính unschedulable).
        """
        result = set(remaining_codes)
        for codes in self.elective_groups.values():
            if any(code in resolved_set for code in codes):
                result -= set(codes)
        return result

    # ==================================================================
    # TÍNH TOÁN ĐỘ ƯU TIÊN / TIÊN QUYẾT
    # ==================================================================
    def _is_eligible(self, code: str, passed_set: Set[str], semester_number: int) -> bool:
        """Môn đủ điều kiện xếp vào `semester_number` nếu:
        - tất cả tiên quyết đã nằm trong passed_set, VÀ
        - suggested_semester (nếu có) <= semester_number (chưa tới kỳ thì chưa xếp).
        """
        course = self.curriculum[code]
        prereqs = course.get("prerequisites", [])
        if not all(p in passed_set for p in prereqs):
            return False

        suggested = course.get("suggested_semester")
        if suggested is not None and suggested > semester_number:
            return False

        return True

    def _calculate_dependents(self, remaining_codes: Set[str]) -> Dict[str, int]:
        """Số môn còn lại phụ thuộc (có tiên quyết) vào từng môn."""
        dependents_count = {code: 0 for code in remaining_codes}
        for code in remaining_codes:
            for prereq in self.curriculum[code].get("prerequisites", []):
                if prereq in dependents_count:
                    dependents_count[prereq] += 1
        return dependents_count

    def _priority_score(
        self, code: str, dependents_count: Dict[str, int], failed_set: Set[str]
    ) -> float:
        """Điểm ưu tiên càng cao thì càng nên xếp sớm."""
        score = dependents_count.get(code, 0) * self.WEIGHT_DEPENDENTS
        if code in failed_set:
            score += self.WEIGHT_RETAKE_BONUS
        score += self.curriculum[code].get("credits", 0) * self.WEIGHT_CREDIT_TIEBREAK
        return score

    # ==================================================================
    # XẾP MÔN VÀO 1 HỌC KỲ (bin-packing theo trần tín chỉ + ràng buộc nhóm tự chọn)
    # ==================================================================
    def _pack_semester(self, candidates, max_credits: int):
        """
        :param candidates: list[(code, is_improvement)] đã sắp theo thứ tự ưu
            tiên mong muốn (môn bắt buộc trước, môn cải thiện sau).
        :return: (selected_codes, selected_improvement_codes)
        """
        selected: List[str] = []
        selected_improvement: List[str] = []
        total_credits = 0
        chosen_groups: Set[str] = set()

        for code, is_improvement in candidates:
            group = self.curriculum[code].get("elective_group")
            if group and group in chosen_groups:
                # Nhóm này đã có 1 môn được chọn trong kỳ này -> bỏ qua môn kia.
                continue

            credits = self.curriculum[code].get("credits", 0)
            if total_credits + credits > max_credits:
                continue

            if is_improvement:
                selected_improvement.append(code)
            else:
                selected.append(code)
            total_credits += credits
            if group:
                chosen_groups.add(group)

        return selected, selected_improvement

    def _build_courses_detail(
        self, selected: List[str], selected_improvement: List[str], failed_set: Set[str]
    ) -> List[Dict[str, Any]]:
        courses_detail: List[Dict[str, Any]] = []
        for code in selected:
            course = self.curriculum[code]
            courses_detail.append(
                {
                    "code": code,
                    "name": course.get("name", ""),
                    "credits": course.get("credits", 0),
                    "is_retake": code in failed_set,
                    "is_improvement": False,
                }
            )
        for code in selected_improvement:
            course = self.curriculum[code]
            courses_detail.append(
                {
                    "code": code,
                    "name": course.get("name", ""),
                    "credits": course.get("credits", 0),
                    "is_retake": False,
                    "is_improvement": True,
                }
            )
        return courses_detail

    # ==================================================================
    # HỌC LỰC / CẢNH BÁO HỌC VỤ
    # ==================================================================
    def _credit_limits_for_gpa(self, gpa: Optional[float]) -> Dict[str, int]:
        if gpa is not None and gpa < self.GPA_WEAK_THRESHOLD:
            return dict(self.CREDIT_LIMITS_WEAK)
        return dict(self.CREDIT_LIMITS_NORMAL)

    def _compute_academic_status(
        self,
        current_semester: int,
        gpa: Optional[float],
        warning_level: int,
        failed_set: Set[str],
        credit_limits: Dict[str, int],
    ) -> Dict[str, Any]:
        year_of_study = ((current_semester - 1) // self.SEMESTERS_PER_YEAR) + 1
        gpa_threshold = self.WARNING_GPA_THRESHOLDS.get(
            year_of_study, self.WARNING_GPA_THRESHOLD_DEFAULT
        )

        debt_credits = sum(self.curriculum[c].get("credits", 0) for c in failed_set)

        gpa_triggers_warning = gpa is not None and gpa < gpa_threshold
        debt_triggers_warning = debt_credits > self.DEBT_CREDITS_WARNING_THRESHOLD
        is_at_warning = gpa_triggers_warning or debt_triggers_warning

        warning_count = warning_level + 1 if is_at_warning else 0
        at_risk_of_dismissal = warning_count >= self.DISMISSAL_WARNING_COUNT

        return {
            "year_of_study": year_of_study,
            "gpa": gpa,
            "is_at_warning": is_at_warning,
            "warning_count": warning_count,
            "at_risk_of_dismissal": at_risk_of_dismissal,
            "credit_limits_applied": credit_limits,
            "debt_credits": debt_credits,
        }


# ----------------------------------------------------------------------
# VÍ DỤ SỬ DỤNG (chạy thử: python scheduler.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import json

    with open("data/curriculum_ictu.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    curriculum_data = data["majors"]["CNTT"]["courses"]

    scheduler = AcademicScheduler(curriculum_data)

    result = scheduler.suggest_next_semester(
        passed_courses=["CNTT.M1", "CNTT.M10", "CNTT.M11", "CNTT.M13"],
        failed_courses=["CNTT.M2"],
        improvement_courses=[],
        current_semester=2,
        gpa=2.6,
        warning_level=0,
    )
    print("=== GỢI Ý KỲ TỚI ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))