"""Private Yandex Object Storage for a single bot instance. Object IDs are random."""

import asyncio
import logging
import os
import re
from contextlib import closing

from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)
# Never remove arbitrary objects from the bucket.
OBJECT = re.compile(r"boardgame-v1/[0-9a-f]{24}/[0-9a-f]{32}\.jpg")
PREFIX = "boardgame-v1/"
ERRORS = (BotoCoreError, ClientError, OSError)


class Photos:
    def __init__(self, client, bucket):
        self.client = client
        self.bucket = bucket

    @classmethod
    def configured(cls):
        bucket = os.getenv("YC_PHOTO_BUCKET", "").strip()
        if not bucket:
            return None
        key = os.getenv("YC_PHOTO_ACCESS_KEY_ID")
        secret = os.getenv("YC_PHOTO_SECRET_ACCESS_KEY")
        if not key or not secret:
            raise ValueError("Для YC_PHOTO_BUCKET нужны оба ключа доступа к хранилищу фото.")
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "s3",
            endpoint_url="https://storage.yandexcloud.net",
            region_name="ru-central1",
            aws_access_key_id=key,
            aws_secret_access_key=secret,
            config=Config(
                connect_timeout=3,
                read_timeout=4,
                retries={"total_max_attempts": 2},
                request_checksum_calculation="when_required",
            ),
        )
        return cls(client, bucket)

    @staticmethod
    def key(session_id, turn):
        value = f"{PREFIX}{session_id}/{turn}.jpg"
        if not OBJECT.fullmatch(value):
            raise ValueError("Некорректный ID фотографии")
        return value

    async def put(self, key, photo):
        await asyncio.to_thread(
            self.client.put_object,
            Bucket=self.bucket,
            Key=key,
            Body=photo,
            ContentType="image/jpeg",
            CacheControl="no-store",
        )

    async def get(self, key):
        def read():
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            with closing(response["Body"]) as stream:
                return stream.read()

        return await asyncio.to_thread(read)

    async def delete(self, key):
        if not OBJECT.fullmatch(key):
            raise ValueError("Некорректный ID фотографии")
        try:
            await asyncio.to_thread(self.client.delete_object, Bucket=self.bucket, Key=key)
        except ERRORS:
            # The next sweep retries deletion. Never log the exception or the object key.
            logger.warning("Не удалось удалить фото. Повтор при следующей очистке.")
            return False
        return True

    async def keys(self):
        params = {"Bucket": self.bucket, "Prefix": PREFIX}
        while True:
            page = await asyncio.to_thread(self.client.list_objects_v2, **params)
            for item in page.get("Contents", []):
                if OBJECT.fullmatch(item["Key"]):
                    yield item["Key"]
            if not page.get("IsTruncated"):
                break
            params["ContinuationToken"] = page["NextContinuationToken"]
