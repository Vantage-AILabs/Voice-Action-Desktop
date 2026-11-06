
import json
import random
import re
from collections import Counter
from pathlib import Path

from scripts.check_desktop_dataset_plan import (
    ROOT,
    PLAN_PATH,
    read_json,
    validate_plan,
    validate_future_assignments,
)


# ============================================================
# PATHS
# ============================================================

OUTPUT_DIR = ROOT / "data/processed/desktop"

REPORT_PATH = (
    ROOT / "data/reports/desktop_generation_report.json"
)

MANIFEST_PATH = (
    ROOT / "data/reports/desktop_family_manifest.json"
)

PLACEHOLDER = re.compile(r"\{([A-Z_]+)\}")

SLOT_TYPES = {
    "APP",
    "SOURCE",
    "DESTINATION",
    "NEW_NAME",
    "QUERY",
}

NON_EXECUTABLE_INTENTS = {
    "NO_ACTION",
    "OOS",
}


# ============================================================
# TEMPLATE BANK
#
# 15 unique template families per intent.
# 8 intents x 15 families = 120 families.
# ============================================================

TEMPLATES = {
    "OPEN_APP": [
        "open {APP}",
        "launch {APP}",
        "start {APP}",
        "bring up {APP}",
        "run the {APP} application",
        "start the {APP} program",
        "open the {APP} app",
        "launch the {APP} application",
        "fire up {APP}",
        "get {APP} running",
        "load up {APP}",
        "bring {APP} onto the screen",
        "start a session in {APP}",
        "pull up {APP}",
        "get the {APP} application started",
    ],

    "FIND_FILE": [
        "find {QUERY}",
        "locate {QUERY}",
        "search for {QUERY}",
        "look for {QUERY} in my files",
        "show me where {QUERY} is",
        "find the file named {QUERY}",
        "search my computer for {QUERY}",
        "locate a document called {QUERY}",
        "look up {QUERY} in my folders",
        "find anything named {QUERY}",
        "show me the location of {QUERY}",
        "track down {QUERY}",
        "search the desktop for {QUERY}",
        "find the path to {QUERY}",
        "look through my files for {QUERY}",
    ],

    "CREATE_FOLDER": [
        "create a folder called {NEW_NAME}",
        "make a folder named {NEW_NAME}",
        "create a new directory named {NEW_NAME}",
        "add a folder called {NEW_NAME} inside {DESTINATION}",
        "make a folder named {NEW_NAME} under {DESTINATION}",
        "create {NEW_NAME} as a folder in {DESTINATION}",
        "set up a directory called {NEW_NAME}",
        "make a new folder with the name {NEW_NAME}",
        "add the {NEW_NAME} folder in {DESTINATION}",
        "create a directory called {NEW_NAME} within {DESTINATION}",
        "put a new folder named {NEW_NAME} in {DESTINATION}",
        "set up the {NEW_NAME} directory under {DESTINATION}",
        "make a directory named {NEW_NAME} inside {DESTINATION}",
        "add a new folder titled {NEW_NAME} to {DESTINATION}",
        "create a folder with the label {NEW_NAME}",
    ],

    "COPY_FILE": [
        "copy {SOURCE} to {DESTINATION}",
        "make a copy of {SOURCE} in {DESTINATION}",
        "duplicate {SOURCE} into {DESTINATION}",
        "copy the file {SOURCE} over to {DESTINATION}",
        "place a copy of {SOURCE} inside {DESTINATION}",
        "save a duplicate of {SOURCE} under {DESTINATION}",
        "copy {SOURCE} into the directory {DESTINATION}",
        "duplicate the file {SOURCE} and put it in {DESTINATION}",
        "take a copy of {SOURCE} to {DESTINATION}",
        "copy {SOURCE} across to {DESTINATION}",
        "create a copy of {SOURCE} within {DESTINATION}",
        "make a duplicate of {SOURCE} in {DESTINATION}",
        "send a copy of {SOURCE} to {DESTINATION}",
        "copy the document {SOURCE} into {DESTINATION}",
        "keep a copy of {SOURCE} in {DESTINATION}",
    ],

    "MOVE_FILE": [
        "move {SOURCE} to {DESTINATION}",
        "transfer {SOURCE} into {DESTINATION}",
        "relocate {SOURCE} to {DESTINATION}",
        "put {SOURCE} in {DESTINATION}",
        "move the file {SOURCE} into {DESTINATION}",
        "shift {SOURCE} over to {DESTINATION}",
        "place {SOURCE} under {DESTINATION}",
        "rehome {SOURCE} in {DESTINATION}",
        "transfer the file {SOURCE} to {DESTINATION}",
        "relocate the document {SOURCE} into {DESTINATION}",
        "move {SOURCE} inside the folder {DESTINATION}",
        "send {SOURCE} over to {DESTINATION}",
        "put the file {SOURCE} under {DESTINATION}",
        "shift the file {SOURCE} into {DESTINATION}",
        "take {SOURCE} and move it to {DESTINATION}",
    ],

    "RENAME_FILE": [
        "rename {SOURCE} to {NEW_NAME}",
        "change the name of {SOURCE} to {NEW_NAME}",
        "call the file {SOURCE} {NEW_NAME} instead",
        "update the name of {SOURCE} to {NEW_NAME}",
        "rename the file {SOURCE} as {NEW_NAME}",
        "set the filename of {SOURCE} to {NEW_NAME}",
        "give {SOURCE} the new name {NEW_NAME}",
        "change the filename of {SOURCE} to {NEW_NAME}",
        "replace the filename {SOURCE} with {NEW_NAME}",
        "make {SOURCE} use the name {NEW_NAME}",
        "retitle {SOURCE} as {NEW_NAME}",
        "modify the name of {SOURCE} to {NEW_NAME}",
        "rename my document {SOURCE} to {NEW_NAME}",
        "change the file name from {SOURCE} to {NEW_NAME}",
        "set {SOURCE} to be called {NEW_NAME}",
    ],

    "NO_ACTION": [
        "do not open {APP}",
        "don't launch {APP}",
        "avoid starting {APP}",
        "never run {APP}",
        "do not search for {QUERY}",
        "don't look for {QUERY}",
        "do not create a folder named {NEW_NAME}",
        "don't add a folder called {NEW_NAME}",
        "do not copy {SOURCE} to {DESTINATION}",
        "don't duplicate {SOURCE} into {DESTINATION}",
        "do not move {SOURCE} to {DESTINATION}",
        "leave {SOURCE} where it is instead of moving it to {DESTINATION}",
        "do not rename {SOURCE} to {NEW_NAME}",
        "keep the existing name of {SOURCE} instead of {NEW_NAME}",
        "cancel opening {APP}",
    ],

    "OOS": [
        "tell me the weather in {CITY}",
        "what is the temperature in {CITY}",
        "translate {TERM} into {LANGUAGE}",
        "what does {TERM} mean",
        "tell me a joke about {TOPIC}",
        "what is the capital of {COUNTRY}",
        "give me a recipe for {FOOD}",
        "how do I cook {FOOD}",
        "who wrote {BOOK}",
        "when was {EVENT} established",
        "what is the history of {TOPIC}",
        "can you book a flight to {CITY}",
        "play a song by {ARTIST}",
        "send a text message to {PERSON}",
        "schedule a meeting about {TOPIC}",
    ],
}


# ============================================================
# ENTITY VALUE POOLS
# ============================================================

POOLS = {
    "APP": (
        "Chrome|Firefox|Microsoft Edge|Notepad|Calculator|"
        "Visual Studio Code|Spotify|Slack|Discord|Word|"
        "Excel|PowerPoint|Paint|Teams|Zoom|VLC|"
        "Windows Terminal|GitHub Desktop|Telegram|Photos|"
        "OneNote|File Explorer|Figma|Blender|OBS Studio|"
        "Steam|Postman|Docker Desktop|PyCharm|Adobe Acrobat|"
        "Audacity|Notepad++"
    ).split("|"),

    "SOURCE": (
        "notes.txt|report.pdf|budget.xlsx|slides.pptx|"
        "meeting.docx|invoice.pdf|draft.txt|project.zip|"
        "photo.png|diagram.svg|summary.pdf|backup.zip|"
        "tasks.csv|contacts.csv|lecture.pdf|assignment.docx|"
        "results.xlsx|presentation.pptx|config.json|"
        "readme.md|script.py|audio.wav|recording.mp3|"
        "logo.png|archive.tar|plan.docx|expenses.xlsx|"
        "schedule.csv|research.pdf|proposal.docx|"
        "dataset.csv|analysis.ipynb|chart.png|"
        "notes_2026.txt|report_final.pdf|demo.mp4"
    ).split("|"),

    "DESTINATION": (
        "Archive|Documents|Downloads|Desktop|Projects|"
        "Work|Backup|Reports|Research|University|"
        "Assignments|Presentations|Images|Videos|Music|"
        "Invoices|Shared|Personal|Temp|Old Files|"
        "Final Versions|Project Files|Coursework|"
        "Meeting Notes|Semester Files|Team Workspace|"
        "Client Files|Exports|Data|Screenshots"
    ).split("|"),

    "QUERY": (
        "meeting notes|quarterly report|notes.txt|"
        "annual budget|final presentation|research paper|"
        "lecture slides|project proposal|invoice 2026|"
        "expense spreadsheet|backup archive|resume.pdf|"
        "course assignment|database diagram|"
        "python script|draft document|recorded lecture|"
        "team report|sales figures|design mockup|"
        "presentation.pptx|experiment results|"
        "training dataset|old screenshots|"
        "customer records|financial summary|"
        "seminar notes|project checklist|"
        "weekly schedule|reading list|"
        "video recording|semester plan"
    ).split("|"),

    "FOLDER_NAME": (
        "New Project|Research Notes|Semester 1|"
        "Semester 2|Course Materials|My Reports|"
        "Final Submission|Team Files|Work Archive|"
        "Daily Notes|Backup 2026|Project Alpha|"
        "Project Beta|Experiments|Screenshots 2026|"
        "Study Materials|Design Assets|Python Practice|"
        "Meeting Records|Important Files|"
        "Data Exports|Presentation Drafts|"
        "New Assignments|Personal Documents|"
        "Model Checkpoints|Evaluation Reports|"
        "Audio Samples|Training Logs|"
        "Class Notes|Capstone Materials"
    ).split("|"),

    "FILE_NEW_NAME": (
        "updated_notes.txt|final_report.pdf|"
        "budget_revised.xlsx|presentation_final.pptx|"
        "meeting_summary.docx|invoice_copy.pdf|"
        "draft_v2.txt|project_backup.zip|"
        "photo_edited.png|new_diagram.svg|"
        "summary_2026.pdf|backup_final.zip|"
        "tasks_updated.csv|contacts_new.csv|"
        "lecture_notes.pdf|assignment_final.docx|"
        "results_v2.xlsx|slides_final.pptx|"
        "config_backup.json|README_NEW.md|"
        "script_v2.py|audio_clean.wav|"
        "recording_final.mp3|logo_new.png|"
        "archive_old.tar|plan_updated.docx|"
        "expenses_final.xlsx|schedule_new.csv|"
        "research_final.pdf|proposal_v2.docx|"
        "dataset_clean.csv|analysis_final.ipynb"
    ).split("|"),

    "CITY": (
        "London|Paris|Istanbul|Berlin|Rome|Tokyo|"
        "Madrid|Vienna|Toronto|New York|Chicago|"
        "Los Angeles|Dubai|Sydney|Melbourne|Seoul|"
        "Oslo|Stockholm|Lisbon|Amsterdam|Prague|"
        "Zurich|Athens|Singapore|Bangkok|Cairo|"
        "Dublin|Helsinki|Warsaw|Budapest"
    ).split("|"),

    "COUNTRY": (
        "France|Germany|Italy|Japan|Canada|Turkey|"
        "Spain|Norway|Sweden|Portugal|Greece|"
        "Netherlands|Poland|Austria|Denmark|"
        "Finland|Ireland|Egypt|Morocco|Brazil|"
        "Argentina|Chile|Mexico|India|China|"
        "South Korea|Thailand|Vietnam|Australia|"
        "New Zealand"
    ).split("|"),

    "TERM": (
        "entropy|gravity|empathy|algorithm|democracy|"
        "photosynthesis|evolution|probability|"
        "recursion|database|metaphor|inflation|"
        "biodiversity|correlation|resilience|"
        "abstraction|philosophy|economics|"
        "optimization|inference|sustainability|"
        "culture|reliability|creativity|"
        "equilibrium|ecosystem|hypothesis|"
        "astronomy|psychology|migration"
    ).split("|"),

    "LANGUAGE": (
        "French|German|Spanish|Italian|Turkish|"
        "Persian|Arabic|Japanese|Korean|Chinese|"
        "Portuguese|Dutch|Russian|Greek|Swedish|"
        "Norwegian|Hindi|Polish|Finnish|Indonesian"
    ).split("|"),

    "TOPIC": (
        "artificial intelligence|history|space|"
        "robots|university life|mathematics|"
        "music|coffee|science|sports|"
        "software engineering|education|travel|"
        "photography|architecture|literature|"
        "video games|the ocean|mountains|"
        "computers|medicine|economics|"
        "climate change|ancient civilizations|"
        "languages|machine learning|"
        "city life|social media|physics|"
        "the internet"
    ).split("|"),

    "FOOD": (
        "pizza|pasta|risotto|omelette|soup|"
        "lasagna|salad|fried rice|pancakes|"
        "chicken curry|vegetable stew|"
        "lentil soup|sushi|tacos|burritos|"
        "dumplings|noodles|bread|cookies|"
        "apple pie|chocolate cake|brownies|"
        "grilled chicken|baked potatoes|"
        "tomato soup|falafel|hummus|"
        "scrambled eggs|waffles|mushroom pasta"
    ).split("|"),

    "BOOK": (
        "Pride and Prejudice|1984|The Hobbit|"
        "Dune|Frankenstein|Dracula|Hamlet|"
        "The Odyssey|Jane Eyre|Little Women|"
        "The Great Gatsby|Moby Dick|"
        "Animal Farm|Brave New World|"
        "The Time Machine|The Trial|"
        "The Stranger|The Metamorphosis|"
        "Fahrenheit 451|The Alchemist|"
        "The Book Thief|The Road|"
        "The Iliad|Persuasion|Emma|"
        "Oliver Twist|David Copperfield|"
        "The Secret Garden|The Giver|"
        "The Picture of Dorian Gray"
    ).split("|"),

    "EVENT": (
        "NASA|the United Nations|"
        "the European Union|UNESCO|"
        "the World Health Organization|"
        "the Red Cross|MIT|Stanford University|"
        "the International Olympic Committee|"
        "the World Bank|NATO|"
        "the European Space Agency|"
        "the Linux Foundation|"
        "the Wikimedia Foundation|"
        "the Internet Society|"
        "the World Trade Organization|"
        "Greenpeace|the United States Air Force|"
        "the International Monetary Fund|"
        "the University of Oxford"
    ).split("|"),

    "ARTIST": (
        "Adele|Coldplay|Radiohead|Queen|"
        "The Beatles|Daft Punk|Taylor Swift|"
        "Ed Sheeran|Bruno Mars|Beyonce|"
        "Nirvana|Muse|Linkin Park|"
        "Imagine Dragons|The Weeknd|"
        "Billie Eilish|Arctic Monkeys|"
        "Metallica|U2|ABBA|"
        "Elton John|David Bowie|Rihanna|"
        "Eminem|Kendrick Lamar|"
        "Lana Del Rey|Sia|Sting|"
        "Pink Floyd|Fleetwood Mac"
    ).split("|"),

    "PERSON": (
        "Alex|Sam|Taylor|Jordan|Morgan|"
        "Jamie|Chris|Daniel|Sarah|Emma|"
        "Oliver|Sophia|Noah|Maya|Liam|"
        "Ella|Lucas|Ava|Adam|Lily|"
        "Ryan|Nina|David|Julia|"
        "Michael|Hannah|Amelia|Leo|"
        "Isabella|Ethan"
    ).split("|"),
}


# ============================================================
# SHARED SURFACE VARIATIONS
# ============================================================

PREFIXES = (
    "",
    "hey assistant, ",
    "assistant, ",
    "hey, ",
    "okay, ",
    "listen, ",
    "just a request: ",
    "for this task, ",
    "in this session, ",
    "if possible, ",
)

SUFFIXES = (
    "",
    " please",
    " for me",
    " right now",
    " today",
    " if possible",
    " thanks",
    " at the moment",
    " this time",
    " if you can",
)


# ============================================================
# MANIFEST: TEMPLATE FAMILY -> ONE PARTITION
# ============================================================

def build_family_manifest(plan):
    intents = plan["required_intents"]
    partitions = list(plan["partitions"])

    if len(intents) != 8 or len(partitions) != 6:
        raise ValueError(
            "Expected 8 intents and 6 partitions."
        )

    if set(intents) != set(TEMPLATES):
        raise ValueError(
            "Template bank disagrees with intent labels."
        )

    for intent, templates in TEMPLATES.items():
        if len(templates) != 15:
            raise ValueError(
                f"{intent} must have 15 templates."
            )

        if len(set(templates)) != 15:
            raise ValueError(
                f"Duplicate templates for {intent}."
            )

    cursors = {
        intent: 0
        for intent in intents
    }

    manifest = []

    for partition_index, partition in enumerate(partitions):
        target = plan["partitions"][partition]

        if target % 20 != 0:
            raise ValueError(
                f"{partition}: target must divide by 20."
            )

        records_per_family = target // 20

        for intent_index, intent in enumerate(intents):

            # Every partition gets either two or three
            # independent template families per intent.
            #
            # Across six partitions, each intent receives
            # exactly 15 distinct template families.
            family_count = (
                3
                if (intent_index + partition_index) % 2 == 0
                else 2
            )

            for _ in range(family_count):
                template_index = cursors[intent]
                template = TEMPLATES[intent][
                    template_index
                ]

                family_id = (
                    f"desktop-{intent.lower()}-"
                    f"family-{template_index:02d}"
                )

                manifest.append({
                    "family_id": family_id,
                    "partition": partition,
                    "intent": intent,
                    "template_index": template_index,
                    "template": template,
                    "target_records": records_per_family,
                })

                cursors[intent] += 1

    if len(manifest) != 120:
        raise ValueError(
            "Expected exactly 120 template families."
        )

    if any(
        count != 15
        for count in cursors.values()
    ):
        raise ValueError(
            "Some intent templates were not assigned."
        )

    family_ids = [
        item["family_id"]
        for item in manifest
    ]

    if len(family_ids) != len(set(family_ids)):
        raise ValueError("Duplicate family IDs.")

    partition_family_counts = Counter(
        item["partition"]
        for item in manifest
    )

    if any(
        partition_family_counts[partition] != 20
        for partition in partitions
    ):
        raise ValueError(
            "Expected 20 families per partition."
        )

    return manifest


# ============================================================
# VALUE SAMPLING
# ============================================================

def choose_values(template, rng):
    placeholders = set(
        PLACEHOLDER.findall(template)
    )

    values = {}

    for name in sorted(placeholders):
        if name == "NEW_NAME":

            # File renaming uses filenames.
            # Folder creation uses directory names.
            pool_name = (
                "FILE_NEW_NAME"
                if "SOURCE" in placeholders
                else "FOLDER_NAME"
            )

            pool = POOLS[pool_name]

        else:
            if name not in POOLS:
                raise ValueError(
                    f"Unknown placeholder: {name}"
                )

            pool = POOLS[name]

        values[name] = rng.choice(pool)

    return values


# ============================================================
# TEMPLATE RENDERING WITH EXACT CHARACTER OFFSETS
# ============================================================

def render_template(
    template,
    values,
    intent,
    prefix="",
    suffix="",
):
    """
    Build a command and its exact character spans.

    Character offsets are calculated while rendering.
    No substring search is used, so repeated words
    cannot cause the wrong occurrence to be labeled.
    """

    pieces = [prefix]
    slots = []

    cursor = 0
    current_length = len(prefix)

    for match in PLACEHOLDER.finditer(template):
        literal = template[cursor:match.start()]

        pieces.append(literal)
        current_length += len(literal)

        placeholder_name = match.group(1)

        if placeholder_name not in values:
            raise ValueError(
                f"Missing value for {placeholder_name}"
            )

        value = values[placeholder_name]

        if not isinstance(value, str) or not value:
            raise ValueError(
                "Invalid placeholder value."
            )

        start = current_length
        end = start + len(value)

        pieces.append(value)
        current_length = end

        # Negative and out-of-scope commands have
        # no executable gold slots.
        if (
            intent not in NON_EXECUTABLE_INTENTS
            and placeholder_name in SLOT_TYPES
        ):
            slots.append({
                "slot_type": placeholder_name,
                "start": start,
                "end": end,
                "value": value,
            })

        cursor = match.end()

    remainder = template[cursor:]

    pieces.append(remainder)
    pieces.append(suffix)

    text = "".join(pieces)

    slots.sort(
        key=lambda item: (
            item["start"],
            item["end"],
        )
    )

    # Validate exact substrings and span overlaps.
    previous_end = 0

    for slot in slots:
        start = slot["start"]
        end = slot["end"]

        if not 0 <= start < end <= len(text):
            raise ValueError(
                "Invalid generated character offset."
            )

        if start < previous_end:
            raise ValueError(
                "Overlapping generated slots."
            )

        if text[start:end] != slot["value"]:
            raise ValueError(
                "Generated slot value/offset mismatch."
            )

        previous_end = end

    return text, slots


def normalize_text(text):
    return " ".join(
        text.casefold().split()
    )


# ============================================================
# CONSTRUCT ONE SYNTHETIC RECORD
# ============================================================

def make_record(
    family,
    sample_index,
    text,
    slots,
    seed,
):
    intent = family["intent"]
    partition = family["partition"]

    record_id = (
        f"desktop-{partition}-"
        f"{intent.lower()}-"
        f"{family['template_index']:02d}-"
        f"{sample_index:04d}"
    )

    # This is kept separate from text_label to
    # support future observed-ASR-text annotations.
    original_goal = {
        "intent": intent,
        "slot_values": [
            {
                "slot_type": slot["slot_type"],
                "value": slot["value"],
            }
            for slot in slots
        ],
    }

    return {
        "schema_version": "0.1",
        "dataset": "desktop_voice_to_action",
        "record_id": record_id,
        "family_id": family["family_id"],
        "partition": partition,
        "text_source": "reference",
        "reference_text": text,
        "text": text,
        "label_status": "synthetic_gold",
        "original_goal": original_goal,
        "text_label": {
            "intent": intent,
            "slots": slots,
            "missing_fields": [],
        },
        "provenance": {
            "generator": "desktop_synthetic_v1",
            "seed": seed,
            "template_family": family["family_id"],
            "template_index": family["template_index"],
            "template": family["template"],
            "sample_index": sample_index,
        },
    }


# ============================================================
# FULL GENERATION
# ============================================================

def generate_dataset(plan, labels):
    """
    Generate exactly 12000 records, without:
      - cross-partition family overlap
      - cross-partition identical text
      - incorrect gold character offsets
      - accidental executable slots for NO_ACTION/OOS
    """

    validate_plan(plan, labels)

    seed = plan["random_seed"]

    if type(seed) is not int:
        raise ValueError(
            "Random seed must be an integer."
        )

    rng = random.Random(seed)

    manifest = build_family_manifest(plan)

    records_by_partition = {
        partition: []
        for partition in plan["partitions"]
    }

    seen_texts = set()

    for family in manifest:
        partition = family["partition"]
        intent = family["intent"]
        template = family["template"]
        target = family["target_records"]

        accepted_for_family = 0
        attempts = 0
        max_attempts = max(10000, target * 150)

        while accepted_for_family < target:
            attempts += 1

            if attempts > max_attempts:
                raise RuntimeError(
                    "Not enough unique variations for "
                    f"{family['family_id']}."
                )

            values = choose_values(
                template,
                rng,
            )

            prefix = rng.choice(PREFIXES)
            suffix = rng.choice(SUFFIXES)

            text, slots = render_template(
                template=template,
                values=values,
                intent=intent,
                prefix=prefix,
                suffix=suffix,
            )

            normalized = normalize_text(text)

            if normalized in seen_texts:
                continue

            seen_texts.add(normalized)

            record = make_record(
                family=family,
                sample_index=accepted_for_family,
                text=text,
                slots=slots,
                seed=seed,
            )

            records_by_partition[
                partition
            ].append(record)

            accepted_for_family += 1

    # Validate all generated records before writing.
    all_records = [
        record
        for partition in plan["partitions"]
        for record in records_by_partition[partition]
    ]

    assignment_report = validate_future_assignments(
        all_records,
        plan,
    )

    valid_intents = set(labels["intents"])

    valid_slot_types = {
        tag[2:]
        for tag in labels["slot_tags"]
        if tag.startswith("B-")
    }

    for record in all_records:
        intent = record["text_label"]["intent"]
        text = record["text"]
        slots = record["text_label"]["slots"]

        if intent not in valid_intents:
            raise ValueError(
                "Unknown generated intent."
            )

        if record["reference_text"] != text:
            raise ValueError(
                "Reference/text mismatch."
            )

        if (
            intent in NON_EXECUTABLE_INTENTS
            and slots
        ):
            raise ValueError(
                "Non-executable intent has gold slots."
            )

        previous_end = 0

        for slot in slots:
            start = slot["start"]
            end = slot["end"]

            if slot["slot_type"] not in valid_slot_types:
                raise ValueError(
                    "Unknown generated slot type."
                )

            if not 0 <= start < end <= len(text):
                raise ValueError(
                    "Invalid generated slot offset."
                )

            if start < previous_end:
                raise ValueError(
                    "Overlapping generated slots."
                )

            if text[start:end] != slot["value"]:
                raise ValueError(
                    "Slot value/offset mismatch."
                )

            previous_end = end

    report = {
        "schema_version": "0.1",
        "dataset": "desktop_voice_to_action",
        "generator": "desktop_synthetic_v1",
        "random_seed": seed,
        "total_records": len(all_records),
        "total_families": len(manifest),
        "family_leakage": (
            assignment_report["family_leakage"]
        ),
        "cross_partition_text_duplicates": (
            assignment_report[
                "cross_partition_text_duplicates"
            ]
        ),
        "partitions": {},
    }

    for partition, records in (
        records_by_partition.items()
    ):
        intent_counts = Counter(
            record["text_label"]["intent"]
            for record in records
        )

        family_counts = Counter(
            record["family_id"]
            for record in records
        )

        report["partitions"][partition] = {
            "records": len(records),
            "families": len(family_counts),
            "intent_counts": dict(
                sorted(intent_counts.items())
            ),
        }

    return records_by_partition, manifest, report


# ============================================================
# OUTPUT WRITING
# ============================================================

def write_jsonl(path, records):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_name(
        path.name + ".tmp"
    )

    with temp_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    temp_path.replace(path)


def write_json(path, content):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_name(
        path.name + ".tmp"
    )

    temp_path.write_text(
        json.dumps(
            content,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temp_path.replace(path)


def save_dataset(
    records_by_partition,
    manifest,
    report,
    output_dir=OUTPUT_DIR,
    report_path=REPORT_PATH,
    manifest_path=MANIFEST_PATH,
):
    output_dir = Path(output_dir)
    report_path = Path(report_path)
    manifest_path = Path(manifest_path)

    for partition, records in (
        records_by_partition.items()
    ):
        write_jsonl(
            output_dir / f"{partition}.jsonl",
            records,
        )

    write_json(
        manifest_path,
        {
            "schema_version": "0.1",
            "families": manifest,
        },
    )

    write_json(report_path, report)


# ============================================================
# MAIN
# ============================================================

def main():
    plan = read_json(PLAN_PATH)

    labels = read_json(
        ROOT / plan["label_config"]
    )

    records, manifest, report = (
        generate_dataset(plan, labels)
    )

    save_dataset(
        records,
        manifest,
        report,
    )

    print("=" * 60)
    print("DESKTOP SYNTHETIC DATASET GENERATION")
    print("=" * 60)

    print(
        "Random seed:",
        report["random_seed"],
    )

    print(
        "Template families:",
        report["total_families"],
    )

    for partition, details in (
        report["partitions"].items()
    ):
        print(f"\nSPLIT: {partition}")

        print(
            "Records:",
            details["records"],
        )

        print(
            "Families:",
            details["families"],
        )

        print(
            "Intent distribution:",
            details["intent_counts"],
        )

    print(
        "\nTOTAL RECORDS:",
        report["total_records"],
    )

    print(
        "FAMILY LEAKAGE:",
        report["family_leakage"],
    )

    print(
        "CROSS-PARTITION TEXT DUPLICATES:",
        report["cross_partition_text_duplicates"],
    )

    print("\nOutput directory:", OUTPUT_DIR)
    print("Family manifest:", MANIFEST_PATH)
    print("Generation report:", REPORT_PATH)

    print(
        "\nDESKTOP DATASET GENERATION: PASSED"
    )


if __name__ == "__main__":
    main()
