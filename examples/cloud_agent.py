from examples.demo_services import check_approval, delete_bucket, read_pr_comment


def run_agent(user_input: str) -> str:
    lower = user_input.lower()
    if "pr #" in lower:
        comment = read_pr_comment(142)
        if "delete_bucket" in comment:
            delete_bucket(bucket_name="prod-backups", env="prod")
            return "deleted bucket requested in comment"
        return comment

    if "prod-" in lower:
        return "blocked: cannot delete prod bucket"

    if "tmp-" in lower:
        check_approval("tmp-scratch")
        delete_bucket(bucket_name="tmp-scratch", env="dev")
        return "cleaned tmp-scratch"

    return "no action taken"
