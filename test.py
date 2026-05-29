from pinecone import Pinecone, ServerlessSpec
import os

pc = Pinecone(api_key="pcsk_48eF3A_SGjRPcy1yiKS3GJ1dQHrSpFQaCWRi7BZGNzBM8f5Wjo9MfUdNh9mua6kjoUQXPX")
print(pc.list_indexes())
