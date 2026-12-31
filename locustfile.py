from locust import HttpUser, between, task

class Student(HttpUser):
    wait_time = between(2, 5)

    @task
    def health(self):
        self.client.get("/health")
