import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple
from sqlalchemy import select, update, delete, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.security import AuthenticatedUser
from app.db.session import is_service_role_session
from app.models.workspace import Workspace
from app.models.conversation import Conversation
from app.models.message import Message
from app.schemas.conversation import ConversationCreate, ConversationUpdate
from app.schemas.message import MessageCreate
from app.services.workspace_service import WorkspaceService, _IN_MEMORY_WORKSPACES

# In-memory storage fallback for local development/testing without live PostgreSQL
_IN_MEMORY_CONVERSATIONS: dict[uuid.UUID, Conversation] = {}
_IN_MEMORY_MESSAGES: dict[uuid.UUID, Message] = {}

_SUPPORTED_GENERATION_STATUSES = frozenset(
    {"completed", "incomplete", "interrupted", "blocked", "failed", "unverified"}
)


class ActiveGenerationConflictError(Exception):
    """Raised when a conversation already has an active generation run."""


def _dbapi_sqlstate(exc: BaseException) -> Optional[str]:
    orig = getattr(exc, "orig", None)
    return getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)


class ConversationService:
    @staticmethod
    async def list_conversations(
        db: Optional[AsyncSession], workspace_id: uuid.UUID, user_id: uuid.UUID
    ) -> Optional[List[Conversation]]:
        """Lists all conversations for a workspace after verifying user ownership."""
        # Check workspace ownership first (IDOR defense)
        workspace = await WorkspaceService.get_workspace(db, workspace_id, user_id)
        if not workspace:
            return None

        if db is not None:
            stmt = (
                select(Conversation)
                .where(
                    Conversation.workspace_id == workspace_id,
                    Conversation.user_id == user_id,
                )
                .order_by(Conversation.created_at.desc())
            )
            result = await db.execute(stmt)
            return list(result.scalars().all())

        return [
            c
            for c in _IN_MEMORY_CONVERSATIONS.values()
            if c.workspace_id == workspace_id and c.user_id == user_id
        ]

    @staticmethod
    async def get_conversation(
        db: Optional[AsyncSession], conversation_id: uuid.UUID, user_id: uuid.UUID
    ) -> Optional[Conversation]:
        """Gets a conversation ensuring user ownership."""
        if db is not None:
            stmt = select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
            result = await db.execute(stmt)
            return result.scalar_one_or_none()

        c = _IN_MEMORY_CONVERSATIONS.get(conversation_id)
        if c and c.user_id == user_id:
            return c
        return None

    @staticmethod
    async def create_conversation(
        db: Optional[AsyncSession],
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        data: ConversationCreate,
    ) -> Optional[Conversation]:
        """Creates a new conversation inside the specified workspace."""
        # Verify workspace exists and belongs to user
        workspace = await WorkspaceService.get_workspace(db, workspace_id, user_id)
        if not workspace:
            return None

        now = datetime.now(timezone.utc)
        conversation = Conversation(
            id=uuid.uuid4(),
            workspace_id=workspace_id,
            user_id=user_id,
            title=data.title.strip() if data.title else "New Conversation",
            created_at=now,
            updated_at=now,
        )

        if db is not None:
            db.add(conversation)
            await db.commit()
            await db.refresh(conversation)
            return conversation

        _IN_MEMORY_CONVERSATIONS[conversation.id] = conversation
        return conversation

    @staticmethod
    async def update_conversation(
        db: Optional[AsyncSession],
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        data: ConversationUpdate,
    ) -> Optional[Conversation]:
        """Renames a conversation after verifying user ownership."""
        now = datetime.now(timezone.utc)

        if db is not None:
            stmt = (
                update(Conversation)
                .where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
                .values(title=data.title.strip(), updated_at=now)
                .returning(Conversation)
            )
            result = await db.execute(stmt)
            updated = result.scalar_one_or_none()
            if updated:
                await db.commit()
            return updated

        c = _IN_MEMORY_CONVERSATIONS.get(conversation_id)
        if c and c.user_id == user_id:
            c.title = data.title.strip()
            c.updated_at = now
            return c
        return None

    @staticmethod
    async def delete_conversation(
        db: Optional[AsyncSession], conversation_id: uuid.UUID, user_id: uuid.UUID
    ) -> bool:
        """Deletes a conversation after verifying user ownership (cascades to messages)."""
        if db is not None:
            stmt = delete(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
            result = await db.execute(stmt)
            if result.rowcount > 0:
                await db.commit()
                return True
            return False

        c = _IN_MEMORY_CONVERSATIONS.get(conversation_id)
        if c and c.user_id == user_id:
            del _IN_MEMORY_CONVERSATIONS[conversation_id]
            # Cascade delete in-memory messages
            to_delete = [
                m_id
                for m_id, m in _IN_MEMORY_MESSAGES.items()
                if m.conversation_id == conversation_id
            ]
            for m_id in to_delete:
                del _IN_MEMORY_MESSAGES[m_id]
            return True
        return False

    @staticmethod
    async def list_messages(
        db: Optional[AsyncSession], conversation_id: uuid.UUID, user_id: uuid.UUID
    ) -> Optional[List[Message]]:
        """Lists messages for a conversation, verifying conversation ownership."""
        conversation = await ConversationService.get_conversation(
            db, conversation_id, user_id
        )
        if not conversation:
            return None

        if db is not None:
            stmt = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.asc())
            )
            result = await db.execute(stmt)
            return list(result.scalars().all())

        return sorted(
            [
                m
                for m in _IN_MEMORY_MESSAGES.values()
                if m.conversation_id == conversation_id
            ],
            key=lambda x: x.created_at,
        )

    @staticmethod
    async def create_message(
        db: Optional[AsyncSession],
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        data: MessageCreate,
        *,
        generation_status: Optional[str] = None,
        generation_metadata: Optional[dict] = None,
    ) -> Optional[Message]:
        """Appends a new message to a conversation after verifying ownership."""
        if data.role == "assistant" and generation_status not in _SUPPORTED_GENERATION_STATUSES:
            raise ValueError(
                "Assistant messages require a supported generation_status"
            )

        conversation = await ConversationService.get_conversation(
            db, conversation_id, user_id
        )
        if not conversation:
            return None

        now = datetime.now(timezone.utc)
        citations = getattr(data, "citations", []) or []
        message = Message(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            role=data.role,
            content=data.content.strip(),
            citations=citations,
            generation_status=generation_status if data.role == "assistant" else None,
            generation_metadata=generation_metadata if data.role == "assistant" else None,
            created_at=now,
        )

        if db is not None:
            db.add(message)
            # Touch conversation updated_at
            conversation.updated_at = now
            await db.commit()
            await db.refresh(message)
            return message

        _IN_MEMORY_MESSAGES[message.id] = message
        conversation.updated_at = now
        return message

    @staticmethod
    async def create_message_pair(
        db: Optional[AsyncSession],
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        user_data: MessageCreate,
        assistant_data: MessageCreate,
        *,
        assistant_generation_status: str,
        assistant_generation_metadata: Optional[dict] = None,
    ) -> Optional[Tuple[Message, Message]]:
        """Atomically persist a user + assistant message pair in a single transaction."""
        if user_data.role != "user":
            raise ValueError("User message in pair must have role='user'")
        if assistant_data.role != "assistant":
            raise ValueError("Assistant message in pair must have role='assistant'")
        if assistant_generation_status not in _SUPPORTED_GENERATION_STATUSES:
            raise ValueError(
                "Assistant messages require a supported generation_status"
            )

        conversation = await ConversationService.get_conversation(
            db, conversation_id, user_id
        )
        if not conversation:
            return None

        now = datetime.now(timezone.utc)
        user_msg = Message(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            role="user",
            content=user_data.content.strip(),
            citations=[],
            generation_status=None,
            generation_metadata=None,
            created_at=now,
        )
        assistant_msg = Message(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            role="assistant",
            content=assistant_data.content.strip(),
            citations=getattr(assistant_data, "citations", []) or [],
            generation_status=assistant_generation_status,
            generation_metadata=assistant_generation_metadata,
            created_at=now + timedelta(microseconds=1),
        )

        if db is not None:
            try:
                db.add(user_msg)
                db.add(assistant_msg)
                conversation.updated_at = assistant_msg.created_at
                await db.commit()
                await db.refresh(user_msg)
                await db.refresh(assistant_msg)
                return user_msg, assistant_msg
            except Exception:
                await db.rollback()
                raise

        _IN_MEMORY_MESSAGES[user_msg.id] = user_msg
        _IN_MEMORY_MESSAGES[assistant_msg.id] = assistant_msg
        conversation.updated_at = assistant_msg.created_at
        return user_msg, assistant_msg

    @staticmethod
    async def create_direct_reply_message_pair(
        service_db: Optional[AsyncSession],
        conversation_id: uuid.UUID,
        current_user: AuthenticatedUser,
        user_data: MessageCreate,
        assistant_data: MessageCreate,
        *,
        assistant_generation_status: str,
        assistant_generation_metadata: Optional[dict] = None,
    ) -> Optional[Tuple[Message, Message]]:
        """Atomically fence active generations and persist a direct-reply message pair.

        In PostgreSQL mode, executes public.create_direct_chat_reply_messages under a
        service-role session bound to the verified user so the conversation row lock
        (FOR UPDATE), active-run check, and both message inserts occur in one transaction.
        """
        if user_data.role != "user":
            raise ValueError("User message in direct reply pair must have role='user'")
        if assistant_data.role != "assistant":
            raise ValueError("Assistant message in direct reply pair must have role='assistant'")
        if assistant_generation_status not in _SUPPORTED_GENERATION_STATUSES:
            raise ValueError(
                "Assistant messages require a supported generation_status"
            )

        user_content = user_data.content.strip()
        assistant_content = assistant_data.content.strip()
        citations = getattr(assistant_data, "citations", []) or []

        if service_db is None:
            return await ConversationService.create_message_pair(
                db=None,
                conversation_id=conversation_id,
                user_id=current_user.id,
                user_data=user_data,
                assistant_data=assistant_data,
                assistant_generation_status=assistant_generation_status,
                assistant_generation_metadata=assistant_generation_metadata,
            )

        if not is_service_role_session(service_db):
            raise PermissionError(
                "Direct reply persistence requires the backend service-role session"
            )
        if service_db.sync_session.info.get("_verified_user_id") != current_user.id:
            raise PermissionError(
                "Service-role session is not bound to the verified user"
            )

        try:
            row = (
                await service_db.execute(
                    text(
                        "SELECT user_message_id, assistant_message_id "
                        "FROM public.create_direct_chat_reply_messages("
                        "    :conversation_id, :user_id, :user_content, :assistant_content, "
                        "    CAST(:assistant_citations AS jsonb), :assistant_generation_status, "
                        "    CAST(:assistant_generation_metadata AS jsonb)"
                        ")"
                    ),
                    {
                        "conversation_id": conversation_id,
                        "user_id": current_user.id,
                        "user_content": user_content,
                        "assistant_content": assistant_content,
                        "assistant_citations": json.dumps(citations),
                        "assistant_generation_status": assistant_generation_status,
                        "assistant_generation_metadata": (
                            json.dumps(assistant_generation_metadata)
                            if assistant_generation_metadata is not None
                            else None
                        ),
                    },
                )
            ).mappings().one()
            await service_db.commit()
        except DBAPIError as exc:
            await service_db.rollback()
            sqlstate = _dbapi_sqlstate(exc)
            if sqlstate == "PZ001" or "ACTIVE_GENERATION_EXISTS" in str(exc):
                raise ActiveGenerationConflictError(
                    "An active generation is already in progress for this conversation."
                ) from exc
            if sqlstate == "42501":
                return None
            raise
        except ActiveGenerationConflictError:
            await service_db.rollback()
            raise
        except Exception as exc:
            await service_db.rollback()
            if "ACTIVE_GENERATION_EXISTS" in str(exc):
                raise ActiveGenerationConflictError(
                    "An active generation is already in progress for this conversation."
                ) from exc
            raise

        now = datetime.now(timezone.utc)
        user_msg = Message(
            id=uuid.UUID(str(row["user_message_id"])),
            conversation_id=conversation_id,
            role="user",
            content=user_content,
            citations=[],
            generation_status=None,
            generation_metadata=None,
            created_at=now,
        )
        assistant_msg = Message(
            id=uuid.UUID(str(row["assistant_message_id"])),
            conversation_id=conversation_id,
            role="assistant",
            content=assistant_content,
            citations=citations,
            generation_status=assistant_generation_status,
            generation_metadata=assistant_generation_metadata,
            created_at=now + timedelta(microseconds=1),
        )
        return user_msg, assistant_msg
