package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment.Comment;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.persistence.identifier.AssignedOrGeneratedIdentifier;
import jakarta.persistence.Cacheable;
import jakarta.persistence.CascadeType;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Lob;
import jakarta.persistence.FetchType;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.JoinTable;
import jakarta.persistence.ManyToMany;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.OneToMany;
import jakarta.persistence.Table;
import jakarta.persistence.Version;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;
import org.hibernate.annotations.Cache;
import org.hibernate.annotations.CacheConcurrencyStrategy;
import org.hibernate.annotations.BatchSize;
import org.hibernate.annotations.CreationTimestamp;
import org.hibernate.annotations.UpdateTimestamp;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

@Entity
@Cacheable
@Table(name = "articles")
@Getter @Setter @NoArgsConstructor
@Cache(usage = CacheConcurrencyStrategy.READ_WRITE, region = "article")
public class Article {
	public Article(Long id) {
		this.id = id;
	}

	public Article(Long id, String slug, String title, String description, String body, Author author, Set<Tag> tags) {
		this(id);
		this.slug = slug;
		this.title = title;
		this.description = description;
		this.body = body;
		this.author = author;
		this.tags = tags;
	}

	@Id
	@AssignedOrGeneratedIdentifier
	private Long id;

	@Version
	@Column(nullable = false)
	private Long version;

	@Column(nullable = false, unique = true)
	private String slug;

	@Column(nullable = false)
	private String title;

	@Column(nullable = false, length = 1000)
	private String description;

	@Lob
	@Column(nullable = false, length = 65535)
	private String body;

	@ManyToOne(fetch = FetchType.LAZY, optional = false)
	@JoinColumn(name = "author_id", nullable = false)
	private Author author;

	@CreationTimestamp
	@Column(name = "created_at", nullable = false, updatable = false)
	private LocalDateTime createdAt;

	@UpdateTimestamp
	@Column(name = "updated_at", nullable = false)
	private LocalDateTime updatedAt;

	@OneToMany(mappedBy = "article", cascade = CascadeType.ALL, orphanRemoval = true)
	@Cache(usage = CacheConcurrencyStrategy.READ_WRITE, region = "article-comments")
	private List<Comment> comments = new ArrayList<>();

	@ManyToMany
	@BatchSize(size = 100)
	@Cache(usage = CacheConcurrencyStrategy.READ_WRITE, region = "article-tags")
	@JoinTable(
			name = "article_tags",
			joinColumns = @JoinColumn(name = "article_id"),
			inverseJoinColumns = @JoinColumn(name = "tag_id"))
	private Set<Tag> tags = new HashSet<>();
}
