import datetime
import os.path
import selenium.common.exceptions
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.wait import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import pandas as pd
from bs4 import BeautifulSoup
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF
import time

# Titles used in decodable phonics readers (used to separate decodable
# books from leveled readers during activity data analysis)
DECODABLE_TITLES = [
    'Are You a Quitter?', 'Barb and Her Car', 'The Bee and the Flea', 'Big Bad Bat',
    'Bob and Nell', 'Boxes and Foxes', 'Bub and the Nut', 'Chase and Chet', 'Chris the Chef',
    'Click, Cluck, and Quack', 'The Clown Who Lost Her Smile', 'The Club', 'Dan the Tan Man',
    'Did It Fit?', 'Don and Dots', 'The Fat Cat', 'A Fat Hat', 'Fixed', 'Fran Goes to the Prom',
    'Fun at Branch Ranch', 'Get the Gag', 'Get the Pets', 'The Girl Who Twirled', 'Goats and Crows',
    'Grand Slam Tennis', 'Have You Ever Seen a Fox?', 'Hot at the Dam', 'I Can Hop',
    'Jake and Gail Go to Spain', 'Jazz with Jill', 'Jig, Jag, and Jog', 'Jill and Bill',
    'JoJo Gets a Yo-Yo', 'Kate and Jake', 'The Kind Knight', 'The King Lost His Ring',
    'Kit and Kim Are Kin', 'Lil, Sal, and Bill', 'The Mare and the Hare', 'Midge Gets a Pet',
    'The Mutt and the Bug', 'My Pug Has Fun', 'Nan and Pap', 'A Nap and a Map', "Nat's Cat",
    'The Nice Mice', 'No More Sad Tunes', 'Phone Photos', 'Planet Blip Blop', 'The Ramp',
    'Red Hen and Rod Rat', 'The Robin', 'Rose the Mole', 'Sam and the Sap', 'The Shell Shop',
    'The Show', 'Skating and Hopping', 'The Storm', 'Swiss Fun Run', 'A Tap and a Pat',
    'Ten Pets', 'Thad and Thelma', 'The Pin with a Tin Fin', 'The Tot and the Pot',
    'A Toy for Roy', 'Trip to the City', 'Vin and Val', 'Whisker Bill', 'Win a Wig',
    'Wrap It Up', 'Yum, Yum Yams', 'The Zim-Zam Man'
]


class Driver:

    def __init__(self):
        """
        Initializes the Selenium Chrome WebDriver.
        """
        self.run_number = 0
        self.driver = webdriver.Chrome()
        self.driver.set_window_size(1294, 696)

    def login(self, username, password):
        """
        Navigates to the Kids A-Z login page and authenticates with the given credentials.

        :param username: Reading A-Z account username.
        :param password: Reading A-Z account password.
        """
        self.username = username
        self.password = password

        try:
            self.driver.get("https://accounts.learninga-z.com/ng/member/login?siteAbbr=kaz")
            WebDriverWait(self.driver, 20).until(lambda x: x.find_element(By.NAME, "username"))
        except selenium.common.exceptions.TimeoutException:
            print("Page timed out, please try again.")
            return

        self.driver.find_element(By.NAME, "username").send_keys(username)
        self.driver.find_element(By.CSS_SELECTOR, ".password-input > .ng-untouched").send_keys(password)
        self.driver.find_element(By.CSS_SELECTOR, ".accounts-primary-btn > .mat-button-wrapper").click()

        if self.driver.find_elements(By.XPATH, '//*[@id="alert-description"]/div[1]/i'):
            print("Incorrect username or password.")
            return

        try:
            WebDriverWait(self.driver, 10).until(
                lambda x: x.find_element(By.XPATH, '//*[@id="manageStudents"]/laz-popover-target/button'))
            WebDriverWait(self.driver, 15).until(
                lambda x: x.find_element(By.ID, "onetrust-accept-btn-handler"))
            self.driver.find_element(By.XPATH, '//*[@id="onetrust-accept-btn-handler"]').click()
        except selenium.common.exceptions.NoSuchElementException:
            print("Could not find cookie consent button.")

        print("Web driver initialized.")

    def get_student_list(self):
        """
        Navigates to the class dashboard and scrapes the roster of student names.

        :return students: DataFrame with a single 'Name' column.
        """
        self.driver.get("https://kidsa-z.com/main/Dashboard#!/overview")

        try:
            WebDriverWait(self.driver, 10).until(
                lambda x: x.find_element(By.XPATH, '//*[@id="manageStudents"]/laz-popover-target/button'))
        except (selenium.common.exceptions.TimeoutException,
                selenium.common.exceptions.NoSuchElementException):
            print("Could not load student roster.")
            return pd.DataFrame(columns=['Name'])

        self.driver.find_element(By.XPATH, '//*[@id="manageStudents"]/laz-popover-target/button').click()
        soup = BeautifulSoup(self.driver.page_source, 'html.parser')

        name_elements = soup.find_all('a', class_='dropdownNav_pageLabel')
        student_list = [element.get_text(strip=True).replace('Profile', '') for element in name_elements]
        students = pd.DataFrame(student_list, columns=['Name'])

        print("Student list acquired.")
        return students

    def get_student_accuracy_data(self, names):
        """
        Iterates through each student and scrapes their skills accuracy data from
        the class skill report page.

        :param names: DataFrame of student names (from get_student_list).
        :return names: Original DataFrame with an appended accuracy column dated today.
        """
        self.driver.get('https://www.kidsa-z.com/main/classreports#!/class/skill/report')
        accuracies = []

        for name in names['Name']:
            print(f"Processing: {name}")

            try:
                students_dropdown = self.driver.find_element(
                    By.XPATH,
                    "//label[text()='Students']/ancestor::lib-drop-down-filter-groups-search//mat-form-field"
                )
                students_dropdown.click()

                options = WebDriverWait(self.driver, 10).until(
                    EC.presence_of_all_elements_located((By.CSS_SELECTOR, "span.mat-option-text"))
                )

                for option in options:
                    if option.text.strip() == name:
                        option.click()
                        break

            except selenium.common.exceptions.TimeoutException:
                print(f"Timeout when finding student filter dropdown for {name}.")

            try:
                try:
                    WebDriverWait(self.driver, 10).until(
                        EC.presence_of_element_located(
                            (By.XPATH, "//table[contains(@class, 'table-reportsTable')]//tr"))
                    )
                except Exception:
                    print(f"Timeout: skills table did not appear for {name}.")
                    accuracies.append(None)
                    continue

                soup = BeautifulSoup(self.driver.page_source, 'html.parser')
                table = soup.find('table', {'class': 'table-data table-full table-reportsTable table-orion'})
                headers = [th.text.strip() for th in table.find_all('th')]

                data = []
                for row in table.find_all('tr')[1:]:
                    row_data = [td.text.strip() for td in row.find_all('td')]
                    data.append(row_data)

            except selenium.common.exceptions.TimeoutException:
                print(f"Skills table not found for {name}. Skipping.")
                accuracies.append(None)
                continue

            accuracy_data = pd.DataFrame(data, columns=headers)
            accuracy_data['Skill'] = accuracy_data['Skill'].apply(
                lambda x: ' '.join(x.split('\n\n')[:-1]) if '\n\n' in x else x
            )
            accuracies.append(
                accuracy_data['Correct'].astype(int).sum() / accuracy_data['Total'].astype(int).sum()
            )

        names[str(datetime.date.today())] = accuracies
        return names

    def navigate_to_student_activity_page(self, student_num):
        """
        Navigates to the activity report for a specific student and sets the date
        range to show all available data.

        :param student_num: Integer index identifying the student in the dropdown.
        """
        self.driver.get("https://www.kidsa-z.com/main/classreports#!/class/activity?subject=")

        if self.run_number > 0:
            self.driver.find_element(By.ID, "studentsDropDown").click()
            self.driver.find_element(By.ID, f'{student_num}-student-option').click()
            WebDriverWait(self.driver, 10).until(lambda x: x.find_element(By.ID, "studentData"))
            try:
                self.driver.find_element(By.XPATH, "//div/ul/li[3]/button").click()
                WebDriverWait(self.driver, 5).until(lambda x: x.find_element(By.ID, "studentData"))
            except selenium.common.exceptions.NoSuchElementException:
                print(f"Could not find data element for student {student_num}.")
        else:
            try:
                WebDriverWait(self.driver, 30).until(lambda x: x.find_element(By.ID, "dateDropDown"))
                self.driver.find_element(By.ID, "dateDropDown").click()
                self.driver.find_element(By.XPATH, '//*[@id="mat-option-4"]/span').click()
                self.driver.find_element(By.ID, "studentsDropDown").click()
                self.driver.find_element(By.ID, f'{student_num}-student-option').click()
                WebDriverWait(self.driver, 30).until(lambda x: x.find_element(By.ID, "studentData"))
                self.driver.find_element(By.XPATH, "//div/ul/li[3]/button").click()
                WebDriverWait(self.driver, 30).until(lambda x: x.find_element(By.ID, "studentData"))
                self.run_number += 1
            except selenium.common.exceptions.NoSuchElementException:
                print(f"Could not find activity data for student {student_num}.")

    def get_cycle_data(self):
        """
        Scrapes the student activity table from the current page.

        :return df: DataFrame of the student's activity data.
        """
        soup = BeautifulSoup(self.driver.page_source, 'html.parser')
        table = soup.find('table', {'id': 'studentData'})
        headers = [th.text.strip() for th in table.find_all('th')]

        data = []
        for row in table.find_all('tr')[1:]:
            row_data = [td.text.strip() for td in row.find_all('td')]
            data.append(row_data)

        return pd.DataFrame(data, columns=headers)

    def get_weekly_readers(self):
        """
        Navigates to the class activity report and scrapes the past 7 days of data.

        :return activity_data: DataFrame of weekly class activity.
        """
        self.driver.get('https://www.kidsa-z.com/main/classreports#!/class/activity?subject=')

        try:
            self.driver.find_element(By.ID, 'dateDropDown').click()
            option_to_click = WebDriverWait(self.driver, 10).until(
                EC.element_to_be_clickable(
                    (By.XPATH, "//span[@class='mat-option-text' and text()=' Last 7 Days ']"))
            )
            option_to_click.click()
            WebDriverWait(self.driver, 3).until(
                lambda x: x.find_element(By.XPATH, '//*[@id="classActivityTable"]'))
        except selenium.common.exceptions.TimeoutException:
            print("Weekly activity table not found.")

        soup = BeautifulSoup(self.driver.page_source, 'html.parser')
        table = soup.find('table', {'class': 'table-data'})

        if not table:
            print("Table not found.")
            return pd.DataFrame()

        headers = [th.text.strip() for th in table.find_all('th')]
        data = []
        for row in table.find_all('tr')[1:]:
            row_data = [td.text.strip() for td in row.find_all('td')]
            data.append(row_data)

        return pd.DataFrame(data, columns=headers)

    def quit(self):
        """
        Closes the WebDriver session.
        """
        self.driver.quit()


class DataHandler:

    def reading_cycle_cleaner(self, dirty_data):
        """
        Filters activity data down to the interaction types that constitute a
        complete reading cycle (Listen, Read, Quiz, Practice Recording) and
        separates decodable phonics readers from leveled readers.

        :param dirty_data: Raw activity DataFrame from the site.
        :return clean_data: Leveled reader interactions with junk columns removed.
        :return filtered_data: Decodable reader interactions.
        """
        cycle_targets = ['Listen', 'Read', 'Quiz', 'Practice Recording']
        cycle_instances = dirty_data[dirty_data['Type'].isin(cycle_targets)]
        clean_data = cycle_instances.copy()
        clean_data['Title'] = clean_data['Title'].str.split('\n').str[0]
        clean_data.drop(columns=['Info', 'Stars'], inplace=True)

        mask = clean_data['Title'].isin(DECODABLE_TITLES)
        filtered_data = clean_data[mask]
        clean_data = clean_data.drop(clean_data[mask].index)

        return clean_data, filtered_data

    def summarize_titles(self, dataframe):
        """
        Aggregates per-interaction activity data into per-title counts of each
        reading cycle step, keeping the most recent date for each title.

        :param dataframe: Cleaned activity DataFrame (from reading_cycle_cleaner).
        :return summary_df: DataFrame indexed by book title with columns for
                            Listen, Read, Quiz, Practice Recording, and Date.
        """
        selected_data = dataframe[['Title', 'Type', 'Date']]
        title_summary = {}

        for _, row in selected_data.iterrows():
            title = row['Title']
            current_type = row['Type']
            current_date = row['Date']

            if title not in title_summary:
                title_summary[title] = {
                    'Listen': 0,
                    'Read': 0,
                    'Quiz': 0,
                    'Practice Recording': 0,
                    'Date': '2020-01-01'
                }

            title_summary[title][current_type] += 1
            title_summary[title]['Date'] = current_date

        summary_df = pd.DataFrame.from_dict(title_summary, orient='index')
        summary_df.sort_values(by='Date', ascending=False, inplace=True)
        summary_df['Date'] = pd.to_datetime(summary_df['Date']).dt.date

        return summary_df


class Plots:
    """Statistical visualization helpers for RAZ reading cycle data."""

    def calculate_chi_square_for_dataframe(self, df):
        """
        Calculates a Chi-square goodness-of-fit statistic for each book title,
        comparing the observed reading cycle counts against an ideal 1:1:3:1
        (Listen:Read:Quiz:Practice Recording) ratio.

        :param df: DataFrame with Listen, Read, Quiz, and Practice Recording columns.
        :return results: DataFrame with Title, Chi-square, and P-value columns.
        """
        expected_values = [1, 1, 3, 1]
        result_list = []

        for idx, row in df[['Listen', 'Read', 'Quiz', 'Practice Recording']].iterrows():
            observed_values = row.tolist()
            chi2, p_value, _, _ = chi2_contingency([observed_values, expected_values], correction=False)
            result_list.append({'Title': idx, 'Chi-square': chi2, 'P-value': p_value})

        return pd.DataFrame(result_list)

    def plot_p_values(self, df, summary_df, name):
        """
        Produces a line chart of reading cycle quality over time and a bar chart
        of the five most recent books, then saves both as PNG files.

        :param df: DataFrame with Chi-square and P-value results.
        :param summary_df: DataFrame with summary data (provides dates for x-axis).
        :param name: Student name used in chart titles.
        """
        plt.plot(summary_df['Date'].tolist()[::-1], df['P-value'].tolist()[::-1])
        plt.title(f"{name}'s RAZ Reading Cycles")
        plt.xticks(summary_df['Date'].tolist()[::-10])
        plt.ylabel('Reading Cycle Quality')
        plt.yticks([0.2, 0.5, 0.8], ['Needs Improvement', 'Not Bad', 'Great RAZ Cycle!'])
        plt.savefig('line.png')
        plt.clf()

        plt.bar(x=np.arange(len(df['Title'].iloc[0:5])), height='P-value', data=df[0:5])
        plt.title(f"{name}'s RAZ Reading Cycles")
        plt.ylabel('Reading Cycle Quality')
        plt.xticks(np.arange(5), summary_df.index[0:5], ha='right', rotation=45, fontsize=10)
        plt.yticks([0.2, 0.5, 0.8], ['Needs Improvement', 'Not Bad', 'Great RAZ Cycle!'])
        plt.savefig('bar.png')
        plt.clf()

    def plot_tab(self, summary_df):
        """
        Renders the five most recent book titles and their cycle counts as a
        standalone table figure and saves it as 'tab.png'.

        :param summary_df: DataFrame with reading cycle summary data.
        """
        table_data = summary_df.transpose().iloc[:, :5]
        # Exclude the 'Date' row — only show cycle step counts
        row_labels = table_data.index[:-1].tolist()
        cell_values = table_data.values[:-1]
        col_labels = [str(c) for c in table_data.columns]

        fig, ax = plt.subplots(figsize=(10, 2.5))
        ax.axis('off')
        tab = ax.table(
            cellText=cell_values,
            rowLabels=row_labels,
            colLabels=col_labels,
            cellLoc='center',
            loc='center'
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(10)
        tab.auto_set_column_width(col=list(range(len(col_labels))))
        plt.tight_layout()
        plt.savefig('tab.png', bbox_inches='tight')
        plt.clf()
        plt.close(fig)


class ReportPDF(FPDF):
    """FPDF subclass that adds a standard header, footer, images, and tables
    to a student reading report PDF."""

    def __init__(self, teacher_name, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_name = teacher_name

    def header(self):
        self.set_font("Arial", "U", 16)
        self.cell(0, 5, f"{self.teacher_name}'s RAZ Toolkit Student Report", align="C", border=0)

    def footer(self):
        self.set_y(-15)
        self.cell(0, 10, str(self.page_no()), align="R")

    def add_image(self, image_path, x, y, w, h):
        """
        Places an image on the current page and advances the cursor below it.

        :param image_path: Path to the image file.
        :param x, y: Position on the page in mm.
        :param w, h: Width and height in mm.
        """
        self.image(image_path, x, y, w, h)
        self.set_y(y + h + 10)

    def create_table(self, dataframe):
        """
        Renders a DataFrame as a bordered table in the PDF, including the index.

        :param dataframe: DataFrame to render.
        """
        self.set_font('Arial', 'B', 12)
        col_width = self.w / (len(dataframe.columns) + 2)
        row_height = self.font_size * 1.5

        self.cell(col_width, row_height, 'Index', border=1)
        for column in dataframe.columns:
            self.cell(col_width, row_height, column, border=1)
        self.ln(row_height)

        self.set_font('Arial', '', 12)
        for idx, row in dataframe.iterrows():
            max_height = 0
            cell_data = [str(idx)] + [str(item) for item in row]
            x_start = self.get_x()
            y_start = self.get_y()

            for item in cell_data:
                self.multi_cell(col_width, row_height, item, border=0)
                max_height = max(max_height, self.get_y() - y_start)
                self.set_xy(x_start + col_width, y_start)
                x_start += col_width

            x_start = self.get_x() - col_width * len(cell_data)
            for i, item in enumerate(cell_data):
                self.multi_cell(col_width, row_height, item, border=1)
                self.set_xy(x_start + col_width * (i + 1), y_start)

            self.ln(max_height)


def student_data(username, password, teacher_name="Teacher"):
    """
    Generates a per-student PDF report showing reading cycle quality charts and
    a summary table of recent books.

    Prompts the user to select students by number from the printed roster, then
    scrapes and processes each selected student's activity data before writing
    the combined report to a dated PDF file.

    :param username: Reading A-Z account username.
    :param password: Reading A-Z account password.
    :param teacher_name: Name used in the PDF header.
    """
    driver = Driver()
    driver.login(username, password)
    names = driver.get_student_list()
    pdf = ReportPDF(teacher_name, "P", "mm", "A4")

    def process_student(num):
        driver.navigate_to_student_activity_page(num)
        cycle_data = driver.get_cycle_data()

        student_name = names.iloc[num]['Name']
        handler = DataHandler()
        clean, decodable = handler.reading_cycle_cleaner(cycle_data)
        summaries = handler.summarize_titles(clean)

        visualizer = Plots()
        results_df = visualizer.calculate_chi_square_for_dataframe(summaries)
        visualizer.plot_p_values(results_df, summaries, student_name)

        # Page 1: bar chart of 5 most recent books + leveled reader summary table
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.set_xy(10, 10)
        pdf.cell(0, 8, student_name)
        pdf.add_image('bar.png', w=165, x=20, y=22, h=115)
        pdf.create_table(summaries[0:5])

        # Page 2: line chart of reading quality over time + decodable reader section
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.set_xy(10, 10)
        pdf.cell(0, 8, f"{student_name} \u2014 Reading History")
        pdf.add_image('line.png', w=165, x=20, y=22, h=115)

        if len(decodable) > 0:
            decodable_summaries = handler.summarize_titles(decodable)
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 8, "Decodable Reader Activity")
            visualizer.plot_tab(decodable_summaries)
            pdf.add_image('tab.png', w=165, x=20, y=pdf.get_y() + 4, h=55)
            pdf.create_table(decodable_summaries[0:5])

    print(names)
    student_list = []
    user_input = input("Input student number to select for a report: ")
    student_list.append(int(user_input))

    while user_input.upper() != 'Q':
        print(names)
        user_input = input(
            "Input another student number to add to the report, or 'Q' to finish and generate: ")
        if user_input.upper() == 'Q':
            break
        try:
            student_list.append(int(user_input))
        except ValueError:
            print("Invalid student number.")

    for student_num in student_list:
        process_student(student_num)

    pdf.output(f'{datetime.date.today()}_{username}_Report.pdf')
    print("Student data report complete.")
    driver.quit()


def class_data(username, password):
    """
    Collects the skills accuracy score for every student in the class and writes
    the results to a dated CSV file in the parent directory.

    :param username: Reading A-Z account username.
    :param password: Reading A-Z account password.
    """
    driver = Driver()
    driver.login(username, password)
    results = driver.get_student_accuracy_data(driver.get_student_list())
    print(results)

    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(parent_dir, f'{datetime.date.today()}_{username}_Accuracy_Report.csv')
    results.to_csv(file_path, index=False)

    print(f'{datetime.date.today()}_{username}_Accuracy_Report.csv created.')
    driver.quit()


def activity_sorting(data):
    """
    Converts the 'Login Time' column from a human-readable duration string to a
    Timedelta and sorts the DataFrame from shortest to longest session.

    :param data: Activity DataFrame with a 'Login Time' column.
    :return data: Sorted DataFrame with Timedelta values in 'Login Time'.
    """
    data['Login Time'] = data['Login Time'].apply(time_delta_to_minutes)
    return data.sort_values('Login Time', ascending=True)


def time_delta_to_minutes(delta_str):
    """
    Parses a human-readable duration string (e.g. '1d 2h 30m') into a Timedelta.

    :param delta_str: Duration string composed of days (d), hours (h), and/or minutes (m).
    :return: pandas Timedelta equivalent to the parsed duration.
    """
    parts = delta_str.split()
    total_minutes = 0
    for part in parts:
        if part.endswith('d'):
            total_minutes += int(part[:-1]) * 24 * 60
        elif part.endswith('h'):
            total_minutes += int(part[:-1]) * 60
        elif part.endswith('m'):
            total_minutes += int(part[:-1])
    return pd.to_timedelta(total_minutes, unit='m')


def weekly_readers(username, password):
    """
    Pulls the past 7 days of class activity and produces a summary CSV indicating
    whether each student has met the weekly reading goal (2 hours of total
    interaction) and the recording goal (3 practice recordings).

    Also prints the list of students who met the time goal and the top 5 by time.

    :param username: Reading A-Z account username.
    :param password: Reading A-Z account password.
    """
    driver = Driver()
    driver.login(username, password)
    activity = driver.get_weekly_readers()
    sorted_data = activity_sorting(activity)
    activity['Practice Recording'] = activity['Practice Recording'].apply(
        lambda x: '0' if x == '-' else x)

    goal_duration = pd.Timedelta(hours=2)
    weekly_data = activity.iloc[:, [0]].copy()
    weekly_data.loc[:, 'Date'] = pd.to_datetime('today').normalize()
    weekly_data.loc[:, 'Time Completed'] = sorted_data['Login Time'].apply(
        lambda x: 'Yes' if x >= goal_duration else 'No')
    weekly_data.loc[:, 'Recording Completed'] = activity['Practice Recording'].apply(
        lambda x: 'Yes' if int(x) >= 3 else 'No')
    weekly_data.loc[:, 'Time Debt'] = sorted_data['Login Time'].apply(
        lambda x: goal_duration - x if x < goal_duration else 'None')

    top_readers = sorted_data.tail(5)
    good_readers = sorted_data[sorted_data['Login Time'] >= goal_duration]

    print("This week's students who met the reading goal:")
    print(good_readers.iloc[:, [0]].to_string(index=False), '\n')
    print("This week's top 5 readers:")
    print(top_readers.iloc[:, [0]].to_string(index=False), '\n')

    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(parent_dir, f'{datetime.date.today()}_{username}_Weekly_Report.csv')
    weekly_data.to_csv(file_path, index=False)
    print(f'{datetime.date.today()}_{username}_Weekly_Report.csv created.')
    driver.quit()


def program():
    """
    Interactive command-line entry point. Prompts for credentials and the
    desired report type, then delegates to the appropriate function.
    """
    print('-' * 10, "Welcome to the RAZ Data Toolkit", '-' * 10)
    username = input("Input username: ")
    password = input("Input password: ")
    print(
        "'C' — Class skills accuracy report (last 30 days)\n"
        "'W' — Weekly reading time and recording check\n"
        "'I' — Individual student reading cycle PDF report"
    )
    user_input = input().strip().upper()

    try:
        if user_input == 'C':
            class_data(username, password)
        elif user_input == 'I':
            student_data(username, password)
        elif user_input == 'W':
            weekly_readers(username, password)
        else:
            print("Unrecognized option. Please enter C, W, or I.")
    except ValueError as ve:
        print(f"Value error: {ve}")


if __name__ == '__main__':
    program()
    input("Press Enter to exit.")
